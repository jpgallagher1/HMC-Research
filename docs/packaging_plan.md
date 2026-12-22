# Packaging Plan: Stripping Data & Scripts Out of Core `chmc` (`src/` Layout)

## Goal
Separate the core `chmc` library from experiment scripts, SLURM launchers, datasets, scratch notebooks, and plotting/filesystem helpers so `chmc` installs and runs anywhere as a standalone Python package (`import chmc`), with zero `sys.path.insert` hacks and zero non-library dependencies in core.

Using the standard PyPA `src/chmc/` layout also avoids macOS case-insensitive APFS collisions (`CHMC/` vs. `chmc/`) during migration and guarantees that `pytest` and scripts always import the installed package rather than shadowing from the working directory.

---

## Target Repository Layout

```text
HMC-Online/
├── pyproject.toml                 # PEP 621 package metadata (no linter bloat)
├── HMC-Research.yml               # Conda environment definition
├── README.md
├── CLAUDE.md
├── src/
│   └── chmc/                      # PURE CORE PACKAGE ONLY (jax + numpy + scipy)
│       ├── __init__.py            # Public package exports
│       ├── datatypes.py           # QP, IntegratorConfig, SolveInfo, ChainState, SampleRecord, ...
│       ├── target.py              # Target, fill_derivatives, and the 6 benchmark target builders
│       ├── hamiltonian.py         # Mass pytrees, Hamiltonian (UU, gradU, hvpU, KK, gradK)
│       ├── solver.py              # fpi, anderson, newton, Iterate
│       ├── integrator.py          # leapfrog_step, avf_step, avf_logdet, build_integrator
│       ├── sampler.py             # init_chain, build_kernel, sample, extract_*
│       ├── ode.py                 # ODE, solve (rk4, DirectAdjoint tsit5)
│       ├── model.py               # Param, Model, real, positive, interval
│       └── metrics.py             # Pure array/chain metrics only (cov, accept_rate, w1_1d, sw1)
├── tests/                         # Top-level test suite (moved from CHMC/tests*)
│   ├── test_v3.py
│   ├── make_golden.py
│   └── data/                      # Golden .npy regression arrays only
│       ├── lf_traj.npy
│       ├── hmc_samples.npy
│       ├── chmc_samples.npy
│       ├── midptNewton_traj.npy
│       └── aa_jaxopt_step.npy
├── data/                          # Tracked datasets (moved off repo root)
│   └── hudson-bay-lynx-hare.csv
├── scripts/                       # Experiment, sweep & plotting scripts (from CHMC/scripts/)
│   ├── databasing.py              # Moved out of CHMC/databasing.py
│   ├── plotting.py                # Moved out of CHMC/plotting.py
│   ├── lotka_volterra/
│   ├── NCC_SIAM_26/
│   ├── banana/
│   ├── gen_gauss/
│   ├── gmm/
│   ├── neals/
│   └── ...
├── pinnacles/                     # SLURM .sh job files (moved from CHMC/pinnacles/)
├── docs/                          # Design docs, reports & historical notes
│   ├── v3plan.md
│   ├── packaging_plan.md
│   ├── benchmark_report.md
│   ├── CHMC_notes.txt             # Moved from repo root
│   └── CHMC_debts.txt             # Moved from repo root
├── sandbox/                       # Git-ignored scratch space (from CHMC/Sandbox/ + test .ipynb)
├── results/                       # Git-ignored chain outputs
└── plots/                         # Git-ignored generated figures
```

---

## What Gets Stripped Out of Core (`src/chmc/`)

1. **Directories moved to repo root:**
   - `CHMC/scripts/` $\rightarrow$ `scripts/`
   - `CHMC/pinnacles/` $\rightarrow$ `pinnacles/`
   - `CHMC/tests/` and `CHMC/tests.py` $\rightarrow$ `tests/` (with scratch notebooks `CHMC/tests/double_pendulum.ipynb` and `CHMC/tests/dp2qp.ipynb` moved into git-ignored `sandbox/`)
   - `CHMC/Sandbox/` $\rightarrow$ `sandbox/`
2. **Root data and notes organized:**
   - `hudson-bay-lynx-hare.csv` $\rightarrow$ `data/hudson-bay-lynx-hare.csv`
   - `CHMC_notes.txt`, `CHMC_debts.txt` $\rightarrow$ `docs/`
3. **Script-only Python modules moved out of core:**
   - `CHMC/databasing.py` $\rightarrow$ `scripts/databasing.py` (ASCII directory-tree writer and hardcoded `.npz` path loader)
   - `CHMC/plotting.py` $\rightarrow$ `scripts/plotting.py` (keeps `matplotlib` completely out of core `chmc` dependencies)
4. **`src/chmc/metrics.py` purified to array-only math:**
   - **Keep & clean (PEP 8 `>= 2`-char names):** `accept_rate(records)`, `cov`, `cov_diag`, `masked_cov_diag`, `max_trace_diff`, `max_diff`.
   - **Promote from `scripts/NCC_SIAM_26/sw1.py`:** pure-JAX `w1_1d`, `build_sw1`, and `build_sw1_prefix`.
   - **Delete from `metrics.py`:** hardcoded `load_result` path builder (already in `scripts/databasing.py`), duplicate `max_τ` (lives in `chmc.target.max_tau`), unfinished stubs (`gen_1d_pdf`, `gen_cdf1D_marginal`), and ad-hoc 2-D grid rejection helpers.

---

## Package Configuration (`pyproject.toml` & `src/chmc/__init__.py`)

### `pyproject.toml`
Minimal standard PEP 621 configuration—core depends only on `jax`, `numpy`, and `scipy`:

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "chmc"
version = "0.3.0"
description = "Matrix-free Hamiltonian and Conservative Hamiltonian Monte Carlo in JAX"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "jax",
    "numpy",
    "scipy",
]

[project.optional-dependencies]
ode = ["diffrax"]
bench = ["numpyro", "matplotlib"]
dev = ["pytest"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

### Editable Installation (Local & Pinnacles Cluster)
Inside the `HMC-Research` conda environment (works completely offline on cluster login/compute nodes without fetching build wheels):

```sh
conda activate HMC-Research
pip install --no-build-isolation --no-deps -e .
```

Once installed, `import chmc` and `from chmc.integrator import build_integrator` work from any directory, notebook, test, or SLURM job without touching `sys.path`.

### `src/chmc/__init__.py`
Re-export the primary package API cleanly so callers can write `import chmc`:
- **Types & config:** `QP`, `SolveInfo`, `IntegratorInfo`, `DebugInfo`, `ChainState`, `SampleRecord`, `IntegratorConfig`, `METHODS`, `build_configs`, `config_for`
- **Targets & models:** `Target`, `fill_derivatives`, `Param`, `Model`, `real`, `positive`, `interval`, `ODE`, `solve`
- **Hamiltonian, integrators & sampling:** `IdentityMass`, `DiagMass`, `DenseMass`, `identity_mass`, `diag_mass`, `dense_mass`, `Hamiltonian`, `build_integrator`, `init_chain`, `build_kernel`, `sample`, `extract_positions`, `extract_momenta`, `extract_energy`

---

## Migration Steps

1. **Update `.gitignore` first (before moving ignored directories):**
   - Replace `CHMC/Sandbox/*` with `sandbox/*`
   - Replace `CHMC/scratch.ipynb` with `scratch.ipynb`
   - Replace `CHMC/scripts/compute_heatmaps/neals_results/*` with `scripts/compute_heatmaps/neals_results/*`
   - Replace `CHMC/pinnacles/neals/tasks.txt` with `pinnacles/neals/tasks.txt`
   - Add Python packaging artifacts: `build/`, `dist/`, `*.egg-info/`, `src/*.egg-info/`

2. **Move non-core directories and files out of `CHMC/`:**
   - `mkdir -p src/chmc data sandbox`
   - Move git-ignored scratch files: `mv CHMC/Sandbox/* sandbox/` (if present) and `git mv CHMC/tests/*.ipynb sandbox/` (or `rm --cached` if untracked scratch).
   - Move tracked directories & files with `git mv`:
     - `git mv CHMC/scripts scripts`
     - `git mv CHMC/pinnacles pinnacles`
     - `git mv CHMC/databasing.py scripts/databasing.py`
     - `git mv CHMC/plotting.py scripts/plotting.py`
     - `git mv CHMC/tests tests` and `git mv CHMC/tests.py tests/test_legacy.py`
     - `git mv hudson-bay-lynx-hare.csv data/hudson-bay-lynx-hare.csv`
     - `git mv CHMC_notes.txt docs/CHMC_notes.txt`
     - `git mv CHMC_debts.txt docs/CHMC_debts.txt`

3. **Move core library modules into `src/chmc/` and remove `CHMC/`:**
   - `git mv` core modules (`datatypes.py`, `target.py`, `integrator.py`, `sampler.py`, `metrics.py`) into `src/chmc/`, `git rm` obsolete `CHMC/hamiltonian.py` and `CHMC/solvers.py`, and remove the empty `CHMC/` directory.
   - Add `pyproject.toml` and `src/chmc/__init__.py`, plus new `v3` core modules (`solver.py`, `ode.py`, `model.py`).
   - Run `pip install --no-build-isolation --no-deps -e .` in `HMC-Research`.

4. **Update downstream path references:**
   - `scripts/lotka_volterra/lv_model.py`: set `DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "hudson-bay-lynx-hare.csv"`.
   - `scripts/lotka_volterra/benchmark_ess.py`: drop `sys.path.insert`, import directly from `chmc`, and hash `Path(chmc.__file__).parent` files in `implementation_sha256`.
   - `pinnacles/**/*.sh`: update `python CHMC/scripts/...` paths to `python scripts/...` as scripts are ported to `v3`.
   - `CLAUDE.md` & `README.md`: document `pip install --no-build-isolation --no-deps -e .` and `pytest -q`.

---

## Verification
1. **Package isolation check:** `src/chmc/` contains only `.py` library modules—zero `.csv`, `.npy`, `.npz`, `.ipynb`, `.sh`, or `matplotlib` imports, and zero `sys.path` mutations anywhere in `src/` or `tests/`.
2. **Location-independent import:** Running `python -c "import chmc; print(chmc.__file__)"` from `/tmp` resolves to `<repo>/src/chmc/__init__.py`.
3. **Test discovery:** Running `pytest -q` from the repository root runs `tests/test_v3.py` cleanly against the installed `chmc` package.
