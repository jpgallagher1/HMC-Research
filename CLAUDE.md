# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code (JAX) comparing standard HMC (leapfrog) with "CHMC": HMC whose proposals come from implicit, energy-conserving integrators (implicit midpoint, AVF) solved by Newton, fixed-point iteration (FPI) or Anderson acceleration (AA). Experiments sample targets such as correlated Gaussians, generalized/p-Gaussians, p-chi, GMMs, Neal's funnel, bananas and Lotka–Volterra. They then compare methods by accuracy (covariance error, W1 / sliced W1, ESS) against iterations and wall-clock time. Experiments run on the **Pinnacles** SLURM cluster (UC Merced).

## Environment and commands

Conda env `HMC-Research` (`HMC-Research.yml`: numpy, scipy, matplotlib, jax). Run everything from the repository root.

```sh
conda activate HMC-Research
python -m pytest CHMC/tests.py -q                                  # core regression tests
python -m pytest CHMC/tests.py::TestIntegrator::test_leapfrog_vs_exact -q
python -m unittest discover -s CHMC/scripts/cov/tests -v           # timed-blocks smoke tests
python -m pytest CHMC/scripts/lotka_volterra/benchmark_tests -q    # LV benchmark tests
python CHMC/tests/make_golden.py                                   # regenerate golden .npy in CHMC/tests/data/
```

Ask before running tests or experiments: they compile JAX code and can be slow on a shared machine. There is no build step and no linter configuration.

`CHMC/tests.py` still constructs `QP(q=..., p=...)`. `QP` now has a single field `x`, so build it as `QP(jnp.concatenate([q, p]))`. Don't use the legacy `QP.from_qp`. Some tests may fail until they are updated.

## Core library (`CHMC/*.py`)

Modules import each other by flat name (`from datatypes import QP`), not as a package. Scripts and tests therefore put `CHMC/` on `sys.path`, usually `sys.path.insert(0, str(Path(__file__).resolve().parents[N]))`. Every entry point sets `jax.config.update("jax_enable_x64", True)`. (The README's `core.py` is now `hamiltonian.py`.)

- `datatypes.py`: `QP` is a JAX-pytree dataclass whose only leaf is the flat vector `x = [q, p]` (shape `(..., 2*dim)`). `.q`, `.p` and `.dim` are views. `IntegratorConfig` (NamedTuple) carries `τ, T, N, tol, max_iter, integrator, AA_m, n_pts, logdet, constant_p, ...`. `gen_configs(taus, Ts, **kw)` returns `configs[i][j]` for `(Ts[i], taus[j])`, with `N = round(T/τ)` and `T` reset to `N*τ`.
- `target.py`: log-densities / pdfs of the targets (`neals_funnel_logpdf`, `gen_p_chi_pdf`, bananas, etc.).
- `hamiltonian.py`: builders that return `H(qp: QP) -> float`, such as `gaussian_hamiltonian(Λ, M⁻¹)` and `logpdf_hamiltonian(logpdf, ...)`; also the symplectic `J` helpers.
- `integrator.py`: `gen_*` factories that take `(gradH, config)` and return a `QP -> QP` map over the whole trajectory `T`:
  - `gen_leapfrog`
  - `gen_midptNewtonFPI` (implicit midpoint)
  - `gen_AVF_FPI_T`, `gen_AVF_AA_T` and `gen_AVF_NewtonFPI_T` (AVF with `n_pts` Gauss quadrature nodes)
- `sampler.py`: `gen_hmc_kernel(H, config)` (always leapfrog) and `gen_chmc_kernel(H, config)`. The CHMC kernel dispatches on `config.integrator`: `'AA'`, `'AVF_FPI_T'`, `'AVF_NewtonFPI_T'`, or otherwise implicit midpoint. Kernels are `jax.lax.scan` bodies:
  - The carry is `[qp, deltaH, accepted]`.
  - With `config.logdet=True`, the per-step output is `carry + [logdet]`, and the acceptance uses `min(1, exp(-ΔH + log|det J|))`.
  - **Sign quirk:** the HMC kernel stores `deltaH = H0 - H*`, while the CHMC kernel stores `H* - H0`. This is kept deliberately so old outputs stay compatible.
- `metrics.py`: accept rate, covariance error (`maxtracediff`, `maxdiff`), W1 helpers, `load_result`. `plotting.py` handles plotting.

Method labels used in scripts and plots: `LF` (HMC leapfrog), `AA`, `Newt`/`Newton` (`AVF_NewtonFPI_T`, where `max_iter` is the Newton cap K), `FPI`. Fixed plot colors: AA C0, LF C1, FPI C2, Newton C3.

## Experiment scripts (`CHMC/scripts/`)

Most subfolders are self-contained sweeps; `old_plot/`, `v0/` and similar folders are legacy. The current work is in `scripts/NCC_SIAM_26/`, which uses a **timed-blocks** pattern (fully described in `scripts/cov/TIMED_BLOCKS.md`):
- A **Configuration** block at the top of each script holds the experiment settings. `argparse` flags (`--output`, `--samples`, `--runs`, `--taus`, `--Ts`, `--keys_from`, ...) override them only for short runs or cluster paths.
- Chains advance in JIT-compiled blocks of 200 transitions. Each block is saved as `METHOD/tau_*/T_*/run_*/block_*.npz`, holding the states, `deltaHs`, `accepted`, `runtime`, `next_key`, and so on.
- Re-running resumes from the last saved block. Use one writer per output directory; a changed grid or settings need a fresh directory.
- Timing excludes compilation, a warm-up block, and saving.
- Paired `*_plots.py` scripts read the blocks and compute metrics against iterations and cumulative time. The Lotka–Volterra benchmark is documented in `scripts/lotka_volterra/BENCHMARK.md`.

Default paths in scripts are sometimes the author's laptop paths (`/Users/johngallagher/...`). On the cluster, pass `--output`.

## Cluster jobs (`CHMC/pinnacles/`)

SLURM `.sh` files mirror the script folders. Each one:
1. `cd`s to `/data/johngallagher/HMC-Research` and runs `conda activate HMC-Research`.
2. Runs a script with `--output /scratch/johngallagher/<run_name>`.

Header comments give the order in which to run the pipeline (sampling job → metrics job → plots job). Results and `plots/` are git-ignored.

## Notes files

`CHMC_notes.txt` (to-do list), `CHMC_debts.txt` (known suspect code), `qp_refactor_todo.txt`, `cleanup_notes.txt`. Check these before refactoring core modules.
