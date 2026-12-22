# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code (JAX) comparing standard HMC (leapfrog) with "CHMC": HMC whose proposals come from implicit, energy-conserving integrators (implicit midpoint, AVF) solved by Newton, fixed-point iteration (FPI) or Anderson acceleration (AA). Experiments sample targets such as correlated Gaussians, generalized/p-Gaussians, p-chi, GMMs, Neal's funnel, bananas and Lotka-Volterra. Experiments run on the **Pinnacles** SLURM cluster (UC Merced).

## Environment and commands

Conda env `HMC-Research` (`HMC-Research.yml`: numpy, scipy, matplotlib, jax). Run everything from the repository root.

```sh
conda activate HMC-Research
pip install --no-build-isolation --no-deps -e .
python -m pytest -q                                                # core v3 test suite (tests/test_v3.py)
python -m pytest scripts/lotka_volterra/benchmark_tests -q         # LV benchmark tests
python -m unittest discover -s scripts/cov/tests -v                # timed-blocks smoke tests
```

Ask before running JAX tests or experiments: they compile JAX code and can be slow on a shared machine. There is no build step and no linter configuration.

## Core library (`src/chmc/`)

Core `chmc` uses a standalone PyPA `src/` layout installed editable (`import chmc` works from any directory with zero `sys.path` mutations). Core depends only on `jax`, `numpy`, and `scipy` (`diffrax` is imported lazily by `chmc.ode` for `method="tsit5"`).

- `src/chmc/datatypes.py`: Two-leaf `QP(qq, pp)`, `SolveInfo`, `IntegratorInfo`, `DebugInfo`, `ChainState(qp, U0)`, `SampleRecord`, `IntegratorConfig`, `METHODS`, `config_for`, and `build_configs(taus, horizons, **kw)`.
- `src/chmc/target.py`: `Target` (`logpdf`, `grad`, `hvp`, `diag_hess`, ...), `fill_derivatives`, and the 6 benchmark families (`gaussian`, `p_gauss`, `p_chi`, `funnel`, `gmm`, `banana`, plus `tridiag_prec` and `max_tau`).
- `src/chmc/hamiltonian.py`: Mass pytrees (`IdentityMass`, `DiagMass`, `DenseMass`, with `dot`, `inv_dot`, `sqrt_dot`, `diag_M`) and `Hamiltonian` (`UU`, `gradU`, `hvpU`, `diag_hessU`, `mass`; methods `KK` and `gradK`; `HH(qp)` is the total energy; built with `Hamiltonian.from_target`).
- `src/chmc/solver.py`: `fpi`, `anderson` and `newton` (CG, GMRES or dense), each one `jax.lax.while_loop` over an `Iterate`. The caller's `at(xx)` computes what the solver needs at `xx`, and the final iterate carries it back (no `jaxopt`).
- `src/chmc/integrator.py`: `gauss_legendre`, `avf_gbar`, `avf_jac`, Schur-reduced `avf_logdet`, `leapfrog_step`, `avf_step`, and `build_integrator`.
- `src/chmc/sampler.py`: `draw_momentum`, `accept_reject`, `init_chain`, `build_kernel` (caches `U0 = U(qq)` across transitions, `delta_H = H(proposal) - H(start)`, finite and `reject_unconverged` guards), `sample`, and `extract_*`.
- `src/chmc/ode.py`: `ODE(rhs, n_states)` and `solve` (static-substep `rk4` and `DirectAdjoint` Diffrax `tsit5`).
- `src/chmc/model.py`: `real`, `positive`, `interval`, `Param`, and `Model` compiling to `Target`.
- `src/chmc/metrics.py`: Pure array metrics (`accept_rate`, `cov`, `cov_diag`, `masked_cov_diag`, `max_trace_diff`, `max_diff`, `w1_1d`, `build_sw1`, `build_sw1_prefix`).

Method labels: `LF`, `FPI`, `AA`, `Newton` (`newton_cg`), `NewtonGMRES`, `NewtonDense`. Fixed plot colors: AA C0, LF C1, FPI C2, Newton C3.

Code style: names follow the math, with one-letter symbols doubled (`qq`, `pp`, `vv`, `UU`, `KK`, `HH`, `GG`, `RR`) and function names written like the expression (`gradU`, `gradK`, `hvpU`, `diag_hessU`). Identifiers are ASCII (`tau`, `beta`, `delta_H`), and Greek letters and equations go in docstrings, which state the equation being implemented. Each module starts with the header block (Description / `USE THE CORRECT ENVIRONMENT:  HMC-Research` / Author / Created / Last Modified / Version). Never name anything `sys`. The style section of `docs/v3plan.md` has the full rules.

## Experiment scripts (`scripts/`)

Most subfolders are self-contained sweeps; `old_plot/`, `*/v0/` and similar folders are legacy and still use the pre-v3 flat imports (pinned to commit `c94e502`; run them from that commit). Active runners ported to `chmc` are `scripts/NCC_SIAM_26/timed_blocks*.py`, `scripts/banana/timed_blocks.py`, `scripts/lotka_volterra/timed_blocks_LV.py` and `scripts/lotka_volterra/benchmark_ess.py`. They use a **timed-blocks** pattern (fully described in `scripts/cov/TIMED_BLOCKS.md`):
- A **Configuration** block at the top of each script holds the experiment settings. `argparse` flags (`--output`, `--samples`, `--runs`, `--taus`, `--Ts`, `--keys_from`, ...) override them only for short runs or cluster paths.
- Chains advance in JIT-compiled blocks of 200 transitions. Each block is saved as `METHOD/tau_*/T_*/run_*/block_*.npz` with `q`, `p`, `deltaHs` (= H_prop - H_init), `accepted`, `runtime`, `cumulative_runtime`, `start_qp`, `end_qp`, `end_pot`, `next_key` (raw `jr.key_data`), and so on.
- Re-running resumes from the last saved block. Use one writer per output directory; a changed grid or settings need a fresh directory. Ported runners write `schema=3` metadata, so pre-v3 output directories cannot be resumed.
- Timing excludes compilation, a warm-up block, and saving.
- Paired `*_plots.py` / `*_sw.py` scripts read the blocks and compute metrics against iterations and cumulative time. The Lotka-Volterra benchmark is documented in `scripts/lotka_volterra/BENCHMARK.md`.
- `IntegratorConfig.reject_unconverged` defaults to `True`: unconverged implicit proposals are rejected.

Default paths in scripts are sometimes the author's laptop paths (`/Users/johngallagher/...`). On the cluster, pass `--output`.

## Cluster jobs (`pinnacles/`)

SLURM `.sh` files mirror the script folders. Each one:
1. `cd`s to `/data/johngallagher/HMC-Research` and runs `conda activate HMC-Research`.
2. Runs a script under `scripts/` with `--output /scratch/johngallagher/<run_name>`.

Header comments give the order in which to run the pipeline (sampling job → metrics job → plots job). Active jobs under `pinnacles/{banana,lotka_volterra,pchi,neals}/` point at `scripts/...`; legacy jobs still reference `CHMC/...` paths from `c94e502`. Results and `plots/` are git-ignored.

## Other directories

- `data/`: tracked datasets (`data/hudson-bay-lynx-hare.csv`).
- `tests/`: `tests/test_v3.py` and golden regression fixtures in `tests/data/` (never overwrite them).
- `docs/`: `v3plan.md`, `packaging_plan.md`, `v3-log.md`, `benchmark_report.md`, `CHMC_notes.txt` (to-do list) and `CHMC_debts.txt` (known suspect code). Check the notes files before refactoring core modules.
- `results/`, `plots/` and `sandbox/` are git-ignored.
