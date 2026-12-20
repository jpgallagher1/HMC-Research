# HMC-Research

Matrix-free Hamiltonian and Conservative Hamiltonian Monte Carlo (`chmc`) in JAX.

## Setup

Use the `HMC-Research` conda environment (`HMC-Research.yml`) and install `chmc` editable from the repository root:

```sh
conda activate HMC-Research
pip install --no-build-isolation --no-deps -e .
```

## Running Tests

```sh
python -m pytest -q
python -m pytest scripts/lotka_volterra/benchmark_tests -q
python -m unittest discover -s scripts/cov/tests -v
```

## Repository Layout

- `src/chmc/`: Standalone core package (`datatypes.py`, `solver.py`, `target.py`, `integrator.py`, `sampler.py`, `ode.py`, `model.py`, `metrics.py`).
- `tests/`: Test suite (`test_v3.py`) and golden regression arrays (`tests/data/`).
- `scripts/`: Experiment, sweep, plotting, and databasing scripts.
- `pinnacles/`: SLURM launcher scripts for the UC Merced Pinnacles cluster.
- `data/`: Tracked datasets (e.g., `hudson-bay-lynx-hare.csv`).
- `docs/`: Architecture plans (`v3plan.md`, `packaging_plan.md`), implementation log (`v3-log.md`), benchmark report, and historical notes (`CHMC_notes.txt`, `CHMC_debts.txt`).
