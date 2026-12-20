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
