# December 4, 2026
# Lotka-Volterra (Hudson Bay lynx-hare) posterior, dim = 7:
#   phi = log(alpha, beta, gamma, delta, hare0, lynx0, sigma); model in lv_model.py.
# The ODE is solved with log-space Stormer-Verlet splitting (ode_solver='verlet').
# Continue each chain in timed blocks of 200 and save each block immediately.
# Same layout as NCC_SIAM_26/timed_blocks_funnel.py (see scripts/cov/TIMED_BLOCKS.md).

import sys
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # CHMC/
sys.path.insert(0, str(HERE))              # lv_model

import jax
jax.config.update("jax_enable_x64", True)
from jax import jit
import jax.random as jr
import jax.numpy as jnp
import numpy as np

from datatypes import QP, gen_configs
from hamiltonian import logpdf_hamiltonian
from sampler import gen_chmc_kernel, gen_hmc_kernel
from lv_model import build_model, DEFAULT_DATA

# =============================================================================
# Configuration
# =============================================================================

dim = 7

n_runs = 4
methods = ['LF', 'AA', 'Newt', 'FPI']
integrators = ['LF', 'AA', 'AVF_NewtonFPI_T', 'AVF_FPI_T']
taus = [0.01, 0.02, 0.04]
Ts = [1.0, 2.0]

block_size = 200
num_samples = 2_000
seed = 1
tol = 1e-3
max_iter = 10                  # K cap for Newton; iteration cap for AA and FPI
m = 4
AA_beta = 0.95
n_pts = 4
init_scale = 0.1               # q0 = prior center + init_scale * N(0, I)

ode_solver = 'verlet'          # 'verlet' (log-space splitting) or 'tsit5' (diffrax)
ode_dt = 0.05                  # Verlet step: 20 steps per year of data
base = Path('/Users/johngallagher/Documents/UCMerced/Research/GitHub/HMC-Online/results/lotka_volterra_blocks')

# Optional overrides for short runs; experiment settings live above.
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
H = logpdf_hamiltonian(log_posterior, None)   # identity mass matrix
lens = np.arange(block_size, num_samples + 1, block_size)

print(f'JAX devices: {jax.devices()}')
print(f'dim: {dim}, block_size: {block_size}, ode_solver: {ode_solver}, ode_dt: {ode_dt}')

base.mkdir(parents=True, exist_ok=True)
parameters = dict(
    schema=2, target='lotka_volterra', dim=dim,
    methods=methods, integrators=integrators, taus=taus, Ts=Ts,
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
    temporary = metadata_path.with_suffix(f'.tmp{os.getpid()}')   # unique: array jobs start together
    temporary.write_text(json.dumps(parameters, indent=2))
    os.replace(temporary, metadata_path)

# =============================================================================
# Sampling
# =============================================================================

t0 = last_print = time.perf_counter()

for h, meth in enumerate(methods):
    if meth not in run_methods:
        continue
    configs = gen_configs(
        taus, Ts, tol=tol, max_iter=max_iter, n_pts=n_pts,
        integrator=integrators[h], gen_gauss=False, AA_beta=AA_beta, AA_m=m,
    )                                   # configs[k][j]: T index, tau index

    for j in range(len(taus)):
        for k in range(len(Ts)):
            config = configs[k][j]
            kernel = gen_hmc_kernel(H, config) if meth == 'LF' else gen_chmc_kernel(H, config)
            scan_sampler = jit(lambda init, keys: jax.lax.scan(kernel, init, keys))

            for i in range(n_runs):
                folder = base / meth / f'tau_{taus[j]}' / f'T_{Ts[k]}' / f'run_{i}'
                folder.mkdir(parents=True, exist_ok=True)

                # Keys depend on (method, tau, T, run) indices; the start point only on the run,
                # so every method and grid point starts run i from the same place.
                key = jr.PRNGKey(seed)
                for index in [h, j, k, i]:
                    key = jr.fold_in(key, index)
                init_key = jr.fold_in(jr.PRNGKey(seed + 1), i)
                q0 = center + init_scale * jr.normal(init_key, (dim,), dtype=jnp.float64)
                qp0 = QP(jnp.concatenate([q0, jnp.zeros(dim)]))
                init = [qp0, jnp.float64(0), jnp.asarray(False)]
                elapsed = 0.0
                start_block = 0

                # Restore the last committed block without replacing earlier data.
                files = sorted(folder.glob('block_*.npz'))
                for l, path in enumerate(files):
                    if path.name != f'block_{l:08d}.npz':
                        raise ValueError(f'Missing block in {folder}')
                if files:
                    with np.load(files[-1]) as data:
                        init = [QP(jnp.asarray(data['end_qp'])),
                                jnp.asarray(data['end_deltaH']), jnp.asarray(data['end_accepted'])]
                        key = jnp.asarray(data['next_key'])
                        elapsed = float(data['cumulative_runtime'])
                        start_block = len(files)
                        assert int(data['stop']) == start_block * block_size

                if start_block >= len(lens):
                    continue

                # Warm up / compile without advancing the saved chain or key.
                warm_keys = jr.split(jr.fold_in(key, 0), block_size)
                jax.block_until_ready(scan_sampler(init, warm_keys))

                for l in range(start_block, len(lens)):
                    next_key, block_key = jr.split(key)
                    chain_keys = jr.split(block_key, block_size)
                    jax.block_until_ready(chain_keys)
                    start_qp = np.asarray(init[0].x)

                    # Timed block: continue from the preceding block's final state.
                    start = time.perf_counter()
                    last, (qps, deltaHs, accepted) = scan_sampler(init, chain_keys)
                    jax.block_until_ready((last, qps, deltaHs, accepted))
                    runtime = time.perf_counter() - start
                    elapsed += runtime

                    # Save only the new 200 transitions, plus the state for restart.
                    path = folder / f'block_{l:08d}.npz'
                    temporary = path.with_suffix('.tmp')
                    with temporary.open('wb') as f:
                        np.savez(
                            f, q=np.asarray(qps.q), p=np.asarray(qps.p),
                            deltaHs=np.asarray(deltaHs), accepted=np.asarray(accepted),
                            runtime=runtime, cumulative_runtime=elapsed,
                            start=l*block_size, stop=(l+1)*block_size, start_qp=start_qp,
                            end_qp=np.asarray(last[0].x), end_deltaH=np.asarray(last[1]),
                            end_accepted=np.asarray(last[2]), next_key=np.asarray(next_key),
                            tau=config.τ, T=config.T, N=config.N,
                        )
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(temporary, path)

                    init = last
                    key = next_key
                    # Progress: every 10 s, then every 60 s once the sweep passes 5 minutes.
                    now = time.perf_counter()
                    if now - last_print >= (10 if now - t0 < 300 else 60):
                        last_print = now
                        print(f'[{now - t0:.0f}s] {meth}: tau={config.τ}, T={config.T}, run={i}, '
                              f'length={(l + 1) * block_size}, '
                              f'accept={float(np.mean(accepted)):.2f}', flush=True)
