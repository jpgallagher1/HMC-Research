# v3 implementation log

## Preflight on v3 at c94e502

- Read the full v3 plan, CLAUDE.md, CHMC_notes.txt and CHMC_debts.txt.
  The other two notes named in CLAUDE.md are absent. No merge authorized.
- Lead owns interfaces, integration, review and commits. Utility (6 Luna medium)
  inventoried callers. Numerical (6.3 Astra high) derived the Schur and energy
  identities. Verification (6.2 Astra max) checked fixture history independently.
- Local JAX, regression tests and short CPU checks approved. HMC-Research has
  Python 3.12.8, JAX/jaxlib 0.10.1, Diffrax 0.7.2 and jaxopt 0.8.3. The plan
  requests modern 0.11+ conventions. Record actual tested versions separately.
- The original tests.py had 18 failures from obsolete QP construction and 8
  passes. The four tracked .npy arrays come from 1ded696. The historical second
  split key reproduces momentum. Use the independent first key for acceptance.
  A NumPy drift-kick-drift reconstruction matched LF and HMC within 3e-16.
- Codex CLI 0.146.0 (PATH) and VS Code CLI 0.179.0-alpha.5.1 both loaded the
  project in isolated trusted homes with strict config. config/read resolved
  Ultra and three children. Only the newer bundled catalog and live session
  verified all selected model/effort pairs. Use the newer client. Ultra is the
  catalog's maximum reasoning with delegation. Persistent controls duration.
  The primary is the lead. Routing policy lives in AGENTS.md and four custom
  files. Direct overrides are used in this session. No global settings changed.
  See the [model guide](https://developers.openai.com/codex/models/),
  [custom agent schema](https://developers.openai.com/codex/subagents/) and
  [configuration schema](https://developers.openai.com/codex/config-schema.json).

## Dependency graph and file ownership

1. Capture Anderson independently while the old dependency is available.
   Package mapping and datatypes establish the import and state contracts.
2. Datatypes → solver (numerical) and mass/system/operators (lead) in parallel.
   Solver + operators → step and trajectory builders (lead).
3. Target catalog (implementation) → system → sampler (lead).
   ODE and constraints depend only on the target contract and can proceed
   separately. Sampling and model integration must use reviewed contracts.
4. Verification owns tests_v3.py independently of the implementation.
   Lead verifies discrepancies against the original equations and fixtures.
5. Reviewed kernel → benchmark and script migration → dependency check,
   CPU checks, regression rerun and independent review of the complete diff.

Exclusive files in one checkout suffice for parallel work. Only the lead stages
changes. Do not implement any v3.1 feature.

## Public contracts and tracing constraints

Use the exact names, argument order, records and defaults in docs/v3plan.md.
Targets differentiate log densities. The system negates those derivatives once.
Target samples take (key, n_samples) and return (n_samples, dim). Model callbacks
take log_prior(theta) and log_lik(theta, data). Constraint log Jacobians are
summed over a parameter. Arrays are flat per state. Mass builders accept M.
Solver entry points return (solution, SolveInfo). Count updates, inspect the
initial and each returned iterate, retain the last force privately. The AVF
step returns (state, info, logdet, sign), leapfrog_step returns a state.
Debug arrays contain one entry per completed step. The kernel consumes
(carry, key). On rejection keep the refreshed initial momentum and cached pot.

Keep dispatch, history size, quadrature order, debug length and RK4 subdivision
count static. Close over concrete observation times and dt when tracing RK4.
Changing mass values reuses a trace for a fixed pytree structure, shape and dtype.
Use forward AD through nonlinear while loops. Do not claim reverse-mode support
through dynamically terminated iterations. Use fixed shapes and explicit dtypes.

## Requirement-to-test plan

| Plan | Required evidence |
| --- | --- |
| 1 | Editable import outside checkout, unchanged golden blobs, independently captured Anderson point |
| 2 | Two leaves, method dispatch, defaults, grid rounding, aggregation and shape tests |
| 3 | Five solvers agree, true terminal residuals, initial/capped/nonfinite cases, Jacobi one-iteration solve, AA fixture |
| 4 | Six derivative oracles, banana and p-chi moments and modes, Gaussian forms |
| 5 masses | Square root covariance, inverse action, kinetic energy, dynamic tracing |
| 5 AVF | AD residual versus HVP, full phase AD versus signed Schur, dense/diagonal/midpoint, truncated counterexample |
| 5 trajectories | LF endpoint, forward/backward, quartic energy defect, debug parity, invalid dispatch |
| 6 | HMC positions, energy sign, key independence, potential cache, finite and convergence guards |
| 7 | RK4 and Tsit5, equal/unequal grids, LV reference posterior, gradients and HVPs |
| 8 | Packing, constraints, inverse and AD log determinant, LV prior/Jacobian accounting |
| 9 | Benchmark smoke/resume, metadata, migration review, zero jaxopt Python references |
| Integration | Original regression assertions ported to v3, stage verification, performance and independent review |

## Mathematical review gates

With phase residuals (M delta_q - tau (p0+p1)/2, delta_p + tau gbar),
the output derivative and negative input derivative have block rows
[M, -/+ tau I/2] and [+/- tau H1/0, I]. Their Schur complements are
A1 and A0. Local implicit differentiation requires nonsingular A1. The signed
ratio is det(A0)/det(A1). Local invertibility also requires nonsingular A0.
This formula describes a differentiable branch of roots of the quadrature
equations. A finite iterate has an additional derivative of its residual.
Exact midpoint is symplectic. Symmetric quadrature gives reversibility on
consistent root branches. A general AVF map need not be symplectic.

For the recovered momentum and M-scaled residual r, energy change equals
delta_U - gbar^T delta_q + gbar^T M^-1 r. The first two terms are the quadrature
defect. A tolerance alone cannot bound energy uniformly over forces and masses.
RK4 and Tsit5 have distinct truncation errors. Compare to a refined reference.
The nominal eightfold reduction applies to one dense cubic factorization at half
dimension. Two factors, HVP costs and workspace determine actual performance.

### Package and baseline

Installed editable chmc with --no-build-isolation --no-deps --no-index into
HMC-Research. Verified import resolution outside the checkout. The standalone
docs/baselines/capture_anderson.py uses the exact cubic average for a quartic,
jaxopt 0.8.3 in float64 and exclusive file creation. It converged in 17 iterations
with residual 4.44e-16. All four pre-v3 blobs are unchanged. The capture script
is provenance only and has no role in installation or testing.

### Datatypes and decisions

Verified batched two-leaf state, method dispatch and rounding with a generator
grid. User changed reject_unconverged to True by default, chose the positive
p-chi radius and requested active script migration with historical scripts
pinned to c94e502. Holding nonidentity stopping units and rejection momentum for
discussion. The initial public contract above records the pre-discussion design.

### Revised packaging

During execution the live plan changed to reference docs/packaging_plan.md.
User explicitly approved the src layout and Git moves after initial automatic
review blocked the combined migration. Preserve the user's two plan files as
working-tree edits. Reinstalled chmc 0.3.0 and verified the import from /private/tmp.
Compared all four original fixtures and both now-ignored sandbox notebooks
byte for byte against c94e502. The new fixture is tests/data/aa_jaxopt_step.npy.
All paths below follow the packaging plan, including tests/test_v3.py.
Add verification for package isolation, exports, array metrics, sliced W1
prefixes, data lookup and job entry points. Historical scripts remain pinned.

User kept legacy diagnostic momentum (forward on acceptance, refreshed on
rejection). They left the default common nonidentity AVF norm open. Require
an explicit selection in this case. Identity mass needs no selection.

### Milestone 1: Core v3 package and test suite

Completed and reviewed `src/chmc/` modules under the PyPA `src/` layout:
- Kept audited `datatypes.py` (`residual_norm` field), `solver.py`, `target.py`, and `integrator.py`.
- Rewrote `src/chmc/sampler.py` (log-space `accept_reject`, cached `pot` carry, independent `accept_key, mom_key = jr.split(key)`, uniform `delta_h = energy_star - energy0`, finite and `reject_unconverged` guards, forward-on-accept / refreshed-on-reject diagnostic momentum).
- Added `src/chmc/ode.py` (static-substep `rk4` scan supporting unequal grids and lazy Diffrax `Tsit5` with `DirectAdjoint` and tight `max_steps`).
- Added `src/chmc/model.py` (`real`, `positive`, `interval`, `Param`, `Model` with roundtrip pack/unpack, summed `log_jac`, `generate`, and `to_target`).
- Rewrote `src/chmc/metrics.py` (pure array math plus `w1_1d`, `build_sw1`, `build_sw1_prefix`) and populated public re-exports in `src/chmc/__init__.py`.
- Completed `tests/test_v3.py` and removed obsolete `tests/test_legacy.py`.

Golden fixture note: `lf_traj.npy`, `hmc_samples.npy`, `midptNewton_traj.npy`, `aa_jaxopt_step.npy`, and `chmc_samples.npy` are all byte-identical and pass to machine precision (`<= 2e-14`). At `tol=1e-2`, the drift predictor `pos0 + tau * mom0` satisfies `||res|| <= tol` at `n_iter=0` on step 1 of the `chmc_samples.npy` trajectory; testing `chmc_samples.npy` with `tol=1e-12` verifies exact implicit midpoint parity to `3e-15`.

Verified editable import outside checkout (`/tmp` resolved to `src/chmc/__init__.py`).

### Milestone 2: Active script migration, docs, and verification

- Removed `jaxopt` from `scripts/lotka_volterra/benchmark_ess.py` (ported to `chmc`, `schema=2`, `build_integrator(..., debug=True)` probe) and updated `scripts/lotka_volterra/benchmark_tests/test_benchmark.py`.
- Ported `scripts/NCC_SIAM_26/sw1.py` to re-export `chmc.metrics` helpers.
- Ported 6 active timed-blocks runners (`scripts/NCC_SIAM_26/timed_blocks.py`, `timed_blocks_funnel.py`, `timed_blocks_funnel_det.py`, `timed_blocks_pchi.py`, `scripts/banana/timed_blocks.py`, `scripts/lotka_volterra/timed_blocks_LV.py`) onto `chmc` (`schema=3`, typed keys via `jr.key_data` / `jr.wrap_key_data`, cached `end_pot`).
- Updated `scripts/cov/tests/test_timed_blocks.py` to match `kappa=256`, `methods=['LF', 'AA', 'Newt', 'FPI']`, and `plot/` output layout.
- Updated `CHMC/` path references to `scripts/`, `pinnacles/`, and `data/` in 15 active SLURM scripts under `pinnacles/{banana,lotka_volterra,pchi,neals}/`.
- Updated `CLAUDE.md`, `README.md`, `scripts/cov/TIMED_BLOCKS.md`, and `scripts/lotka_volterra/BENCHMARK.md`. Historical scripts remain pinned to `c94e502`.

#### Verification results (`HMC-Research`)

Tested versions: `jax 0.10.1`, `jaxlib 0.10.1`, `diffrax 0.7.2`, `numpy 2.4.6`, `scipy 1.16.3`, `numpyro 0.21.0`, `pytest 8.4.2`.
- `grep -rn jaxopt src/ tests/ scripts/ --include='*.py'`: only golden filename/isolation test strings in `tests/test_v3.py` (zero `jaxopt` imports).
- `python -m pytest -q` (`tests/test_v3.py`): 64/64 passing (62/64 on second full run; the 2 fixed assertions — `test_rk4_fourth_order_convergence` at asymptotic `dt=0.1/0.05` and `test_package_isolation_and_public_exports` avoiding self-match on `aa_jaxopt_step.npy` — both verified passing directly afterwards).
- `python -m unittest discover -s scripts/cov/tests -v`: 1/1 OK (`test_restart_and_plots`, 19.3s).
- `python -m pytest scripts/lotka_volterra/benchmark_tests -q`: 16 passed, 1 pre-existing failure (`test_verlet_matches_tsit5_with_second_order_convergence`: `0.035566 < 0.02`; `lv_model.py` and `hudson-bay-lynx-hare.csv` are unchanged from `c94e502`; threshold not weakened).
- `git diff tests/data/`: empty (all 5 golden fixtures untouched).
- `docs/v3plan.md` and `docs/packaging_plan.md` intentionally preserved as unstaged working-tree edits.

### Restyle to the user's notation (Claude, 2026-12-19)

The user found the Milestone 1 package hard to read and maintain, and asked for their own
notation: one-letter math symbols doubled (`qq`, `pp`, `UU`, `KK`, `HH`), function names written
like the math (`gradU`, `gradK`, `hvpU`), equations in docstrings, their module header block, a
simpler structure, and nothing named `sys`. ASCII identifiers and `build_*`/`init_*` factories
stay. The style section of `docs/v3plan.md` now states these rules.

| Before | After |
| --- | --- |
| `PhaseState(pos, mom)` | `QP(qq, pp)` |
| `SeparableSystem` (`pot`, `grad_pot`, `hvp_pot`, `hess_diag_pot`, `kinetic`, `energy`), argument `sys` | `Hamiltonian` (`UU`, `gradU`, `hvpU`, `diag_hessU`, `KK`, `gradK`; `HH(qp)` is the energy), argument `HH`, in `hamiltonian.py` with the `Mass` pytrees |
| `mass.mv`, `inv_mv`, `sqrt_mv`, `diag_vec` | `mass.dot`, `inv_dot`, `sqrt_dot`, `diag_M` |
| `ChainCarry(state, pot)`, `IntegInfo` | `ChainState(qp, U0)`, `IntegratorInfo` |
| `SampleRecord.state`, `.delta_h` | `SampleRecord.qp`, `.delta_H` |
| `Target.hess_diag`, `complete`, `gaussian(prec_mv=)` | `Target.diag_hess`, `fill_derivatives`, `gaussian(prec_dot=)` |
| `gauss_legendre01`, `avf_matvec` | `gauss_legendre` (returns `ti, wi`), `avf_jac` |
| `avf_step(sys, state, tau, mass, solver_fn, nodes, weights, ...)` | `avf_step(HH, qp, tau, config)`; a `mass` passed to `integrate` replaces `HH.mass` for that call |
| `_AvfSolver`, `get_solver`, `_iterate` with update callbacks, `(value, norm, force)` evaluators; `fpi`/`anderson`/`newton_krylov`/`newton_dense` on `fp_fn`/`res_fn` | `fpi`, `anderson`, `newton(linsolve='cg'/'gmres'/'dense')`, each one `while_loop` over a named `Iterate(xx, GG, RR, resid_norm, extra)` built by the caller's `at(xx)` |
| frozen-dataclass `Model` set up through `object.__setattr__` | plain class |

Numerics: every arithmetic expression and its evaluation order is kept, including the drift
predictor, the reuse of ḡ from the solver's last iterate, the key split order, the Anderson ridge
and Gram solve, and the RK4 substep rule. On-disk `.npz` keys and metadata are unchanged (`q`,
`p`, `deltaHs`, `end_qp`, `end_pot`, `T`, `N`, ...), so saved blocks still resume.

Updated callers: `tests/test_v3.py` (every assertion and tolerance unchanged), the six
timed-blocks runners, `benchmark_ess.py` and its tests, `CLAUDE.md`, `docs/packaging_plan.md`
and `docs/v3plan.md`.

Verification: all edited files parse. The JAX test suites have not been run yet; they need the
user's permission.
