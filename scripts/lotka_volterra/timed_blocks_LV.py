# December 4, 2026 (ported to chmc v3)
# Lotka-Volterra (Hudson Bay lynx-hare) posterior, dim = 7.

import sys
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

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
    Target,
    build_configs,
    build_kernel,
    init_chain,
)
from lv_model import build_model, DEFAULT_DATA

# =============================================================================
# Configuration
# =============================================================================

dim = 7

n_runs = 4
methods = ['LF', 'AA', 'Newt', 'FPI']
method_keys = ['LF', 'AA', 'NewtonDense', 'FPI']
taus = [0.01, 0.02, 0.04]
Ts = [1.0, 2.0]

block_size = 200
num_samples = 2_000
seed = 1
tol = 1e-3
max_iter = 10
m = 4
AA_beta = 0.95
n_pts = 4
init_scale = 0.1

ode_solver = 'verlet'
ode_dt = 0.05
base = Path('/Users/johngallagher/Documents/UCMerced/Research/GitHub/HMC-Online/results/lotka_volterra_blocks')

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=base)
parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
parser.add_argument('--samples', type=int, default=num_samples)
parser.add_argument('--runs', type=int, default=n_runs)
parser.add_argument('--taus', type=float, nargs='+', default=taus)
parser.add_argument('--Ts', type=float, nargs='+', default=Ts)
parser.add_argument('--methods', nargs='+', choices=methods, default=methods)
parser.add_argument('--ode_dt', type=float, default=ode_dt)
parser.add_argument('--ode_solver', choices=['verlet', 'tsit5'], default=ode_solver)
args = parser.parse_args()
base = args.output
data_path = args.data
num_samples = args.samples
n_runs = args.runs
taus = args.taus
Ts = args.Ts
run_methods = args.methods
ode_dt = args.ode_dt
ode_solver = args.ode_solver

if not data_path.exists():
    raise FileNotFoundError(f'No lynx-hare data at {data_path}; pass --data')
assert block_size > 0 and num_samples > 0 and num_samples % block_size == 0
assert n_runs > 0 and max_iter > 0 and m > 0 and n_pts > 0
assert all(np.isfinite(x) and x > 0 for x in [*taus, *Ts, tol, ode_dt])

# =============================================================================
# Derived quantities and metadata
# =============================================================================

log_posterior, _, center = build_model(data_path, ode_dt=ode_dt, ode_solver=ode_solver)
system = SeparableSystem.from_target(Target(dim, log_posterior))
lens = np.arange(block_size, num_samples + 1, block_size)

print(f'JAX devices: {jax.devices()}')
print(f'dim: {dim}, block_size: {block_size}, ode_solver: {ode_solver}, ode_dt: {ode_dt}')

base.mkdir(parents=True, exist_ok=True)
parameters = dict(
    schema=3, target='lotka_volterra', dim=dim,
    methods=methods, integrators=method_keys, taus=taus, Ts=Ts,
    block_size=block_size, seed=seed, tol=tol, max_iter=max_iter,
    AA_m=m, AA_beta=AA_beta, n_pts=n_pts, init_scale=init_scale,
    ode_solver=ode_solver, ode_dt=ode_dt,
    data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
    jax_version=jax.__version__, backend=jax.default_backend(),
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

for h, meth in enumerate(methods):
    if meth not in run_methods:
        continue
    integrator, solver = METHODS[method_keys[h]]
    configs = build_configs(
        taus, Ts, integrator=integrator, solver=solver,
        tol=tol, max_iter=max_iter, n_pts=n_pts, aa_beta=AA_beta, aa_hist=m,
    )

    for j in range(len(taus)):
        for k in range(len(Ts)):
            config = configs[k][j]
            kernel = build_kernel(system, config)
            scan_sampler = jax.jit(lambda carry, keys: jax.lax.scan(kernel, carry, keys))

            for i in range(n_runs):
                folder = base / meth / f'tau_{taus[j]}' / f'T_{Ts[k]}' / f'run_{i}'
                folder.mkdir(parents=True, exist_ok=True)

                key = jr.key(seed)
                for index in [h, j, k, i]:
                    key = jr.fold_in(key, index)
                init_key = jr.fold_in(jr.key(seed + 1), i)
                q0 = center + init_scale * jr.normal(init_key, (dim,), dtype=jnp.float64)
                init = init_chain(system, PhaseState(q0, jnp.zeros(dim)))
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

                if start_block >= len(lens):
                    continue

                warm_keys = jr.split(jr.fold_in(key, 0), block_size)
                jax.block_until_ready(scan_sampler(init, warm_keys))

                for l in range(start_block, len(lens)):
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
                              f'length={(l + 1) * block_size}, '
                              f'accept={float(np.mean(records.accepted)):.2f}', flush=True)
