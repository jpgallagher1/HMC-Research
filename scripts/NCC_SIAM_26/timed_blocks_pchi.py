# October 26, 2026 (ported to chmc v3)
# p-chi (default p = 4, d = 400; --p, --d), 1-D radial target (centered Laplace start).

from pathlib import Path
import argparse
import json
import os
import platform
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.random as jr
import jax.numpy as jnp
import numpy as np

from chmc import (
    METHODS,
    ChainCarry,
    PhaseState,
    SeparableSystem,
    build_configs,
    build_kernel,
    init_chain,
)
from chmc.target import p_chi

# =============================================================================
# Configuration
# =============================================================================

p = 4
d = 400

n_runs = 10
methods = ['LF', 'AA', 'Newton', 'FPI']
method_keys = ['LF', 'AA', 'Newton', 'FPI']
taus = [0.1]
Ts = [4.0]

block_size = 200
num_samples = 10_000
match_time_to = 'AA'
extend_methods = ['LF', 'FPI']
seed = 1
tol = 1e-3
max_iter = 10
m = 3
n_pts = 6
results = Path('/Users/johngallagher/Documents/UCMerced/Research/GitHub/HMC-Online/results')

parser = argparse.ArgumentParser()
parser.add_argument('--p', type=int, default=p)
parser.add_argument('--d', type=int, default=d)
parser.add_argument('--output', type=Path, default=None)
parser.add_argument('--samples', type=int, default=num_samples)
parser.add_argument('--runs', type=int, default=n_runs)
parser.add_argument('--taus', type=float, nargs='+', default=taus)
parser.add_argument('--Ts', type=float, nargs='+', default=Ts)
parser.add_argument('--only_T', type=float, nargs='+', default=None)
args = parser.parse_args()
p, d = args.p, args.d
base = args.output or results / f'pchi_p{p}_d{d}_blocks'
num_samples = args.samples
n_runs = args.runs
taus = args.taus
Ts = args.Ts
only_Ts = args.only_T or Ts
assert all(T in Ts for T in only_Ts), 'only_T must be in Ts'

assert block_size > 0 and num_samples > 0 and num_samples % block_size == 0
assert n_runs > 0 and max_iter > 0 and m > 0 and n_pts > 0
assert all(np.isfinite(x) and x > 0 for x in [*taus, *Ts, tol])

# =============================================================================
# Derived quantities and metadata
# =============================================================================

target = p_chi(dof=d, power=p)
system = SeparableSystem.from_target(target)
lens = np.arange(block_size, num_samples + 1, block_size)
q_center = float(target.mode[0])
q_sd = 1.0 / float(jnp.sqrt((p - 1) * q_center ** (p - 2) + (d - 1) / q_center ** 2))

print(f'JAX devices: {jax.devices()}')
print(f'p: {p}, d: {d}, block_size: {block_size}')

base.mkdir(parents=True, exist_ok=True)
parameters = dict(
    schema=3, target='pchi', p=p, d=d, dim=1, init='laplace',
    methods=methods, integrators=method_keys, taus=taus, Ts=Ts,
    block_size=block_size, num_samples=num_samples, match_time_to=match_time_to,
    extend_methods=extend_methods, seed=seed, tol=tol, max_iter=max_iter,
    AA_m=m, n_pts=n_pts, jax_version=jax.__version__, backend=jax.default_backend(),
    host=os.environ.get('SLURM_CLUSTER_NAME', platform.node()),
)
metadata_path = base / 'metadata.json'
if metadata_path.exists():
    if json.loads(metadata_path.read_text()) != parameters:
        raise ValueError('Saved settings differ. Use a new output directory.')
else:
    temporary = metadata_path.with_suffix(f'.tmp{os.getpid()}')
    temporary.write_text(json.dumps(parameters, indent=2))
    os.replace(temporary, metadata_path)

# =============================================================================
# Sampling
# =============================================================================

t0 = last_print = time.perf_counter()

for h, meth in sorted(enumerate(methods), key=lambda hm: hm[1] != match_time_to):
    integrator, solver = METHODS[method_keys[h]]
    configs = build_configs(
        taus, Ts, integrator=integrator, solver=solver,
        tol=tol, max_iter=max_iter, n_pts=n_pts, aa_beta=1.0, aa_hist=m,
    )

    for j in range(len(taus)):
        for k in range(len(Ts)):
            if Ts[k] not in only_Ts:
                continue
            config = configs[k][j]
            kernel = build_kernel(system, config)
            scan_sampler = jax.jit(lambda carry, keys: jax.lax.scan(kernel, carry, keys))

            for i in range(n_runs):
                folder = base / meth / f'tau_{taus[j]}' / f'T_{Ts[k]}' / f'run_{i}'
                folder.mkdir(parents=True, exist_ok=True)

                key = jr.key(seed)
                for index in [h, j, k, i]:
                    key = jr.fold_in(key, index)
                key, init_key = jr.split(key)
                z = jr.normal(init_key, shape=(2,), dtype=jnp.float64)
                pos0 = jnp.array([q_center + q_sd * z[0]])
                assert float(pos0[0]) > 0.0, 'centered start must have q > 0'
                init = init_chain(system, PhaseState(pos0, jnp.array([z[1]])))
                elapsed = 0.0
                start_block = 0

                files = sorted(folder.glob('block_*.npz'))
                for l, path in enumerate(files):
                    if path.name != f'block_{l:08d}.npz':
                        raise ValueError(f'Missing block in {folder}')
                if files:
                    with np.load(files[-1]) as data:
                        end_pos, end_mom = jnp.split(jnp.asarray(data['end_qp']), 2)
                        init = ChainCarry(PhaseState(end_pos, end_mom), jnp.asarray(data['end_pot']))
                        key = jr.wrap_key_data(jnp.asarray(data['next_key']))
                        elapsed = float(data['cumulative_runtime'])
                        start_block = len(files)
                        assert int(data['stop']) == start_block * block_size

                target_time = None
                if meth in extend_methods:
                    ref_files = sorted((base / match_time_to / f'tau_{taus[j]}' / f'T_{Ts[k]}'
                                        / f'run_{i}').glob('block_*.npz'))
                    if len(ref_files) < len(lens):
                        raise ValueError(f'{match_time_to} must finish {num_samples} samples first: '
                                         f'tau={taus[j]}, T={Ts[k]}, run={i}')
                    with np.load(ref_files[len(lens) - 1]) as data:
                        target_time = float(data['cumulative_runtime'])

                def more_blocks(l, elapsed):
                    return l < len(lens) or (target_time is not None and elapsed < target_time)

                if not more_blocks(start_block, elapsed):
                    continue

                warm_keys = jr.split(jr.fold_in(key, 0), block_size)
                jax.block_until_ready(scan_sampler(init, warm_keys))

                l = start_block
                while more_blocks(l, elapsed):
                    next_key, block_key = jr.split(key)
                    chain_keys = jr.split(block_key, block_size)
                    jax.block_until_ready(chain_keys)
                    start_qp = np.asarray(jnp.concatenate(init.state))

                    start = time.perf_counter()
                    last, records = scan_sampler(init, chain_keys)
                    jax.block_until_ready((last, records))
                    runtime = time.perf_counter() - start
                    elapsed += runtime

                    path = folder / f'block_{l:08d}.npz'
                    temporary = path.with_suffix('.tmp')
                    with temporary.open('wb') as f:
                        np.savez(
                            f, q=np.asarray(records.state.pos), p=np.asarray(records.state.mom),
                            deltaHs=np.asarray(records.delta_h), accepted=np.asarray(records.accepted),
                            runtime=runtime, cumulative_runtime=elapsed,
                            start=l * block_size, stop=(l + 1) * block_size, start_qp=start_qp,
                            end_qp=np.asarray(jnp.concatenate(last.state)),
                            end_pot=np.asarray(last.pot),
                            end_deltaH=np.asarray(records.delta_h[-1]),
                            end_accepted=np.asarray(records.accepted[-1]),
                            next_key=np.asarray(jr.key_data(next_key)),
                            tau=config.tau, T=config.horizon, N=config.n_steps,
                        )
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(temporary, path)

                    init = last
                    key = next_key
                    now = time.perf_counter()
                    if now - last_print >= (10 if now - t0 < 300 else 60):
                        last_print = now
                        print(f'[{now - t0:.0f}s] {meth}: tau={config.tau}, T={config.horizon}, run={i}, '
                              f'length={(l + 1) * block_size}', flush=True)
                    l += 1

print(f'Done in {time.perf_counter() - t0:.0f}s, saved to {base}')
