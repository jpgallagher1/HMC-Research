# v3: matrix-free integrators, one sampler, HVP-ready targets, model/ODE specification

## Context
The architecture is changing to work through matrix-vector products. Sampling never builds a full Jacobian or Hessian. For a separable H = U(q) + ½ pᵀM⁻¹p, the AVF step reduces to a d-dimensional system in q₁. The Newton operator for that system (the M⁻¹·AVF-Hessian "Q block") is applied through Hessian-vector products (HVPs).

Targets therefore become objects that can supply ∇U and HVPs, either hand-coded or by autodiff. There is **one** kernel and **one** sampler: `config.integrator` (`leapfrog` or `avf`) picks HMC or CHMC, and `config.solver` is optional and required for `avf`. Implicit midpoint is dropped as a separate method.

New `model.py` and `ode.py` start a Stan-like way to specify models:
- named, constrained parameters
- priors and a likelihood
- ODE solves

A model compiles down to the same Target.

v3 is a fresh branch from main. Core files:
- new: `solver.py`, `model.py`, `ode.py`
- rewritten: `integrator.py`, `sampler.py`, `target.py`
- trimmed: `datatypes.py`, `hamiltonian.py`

### The q-system the code solves
The AVF step is:

- q₁ = q₀ + τM⁻¹p̄
- p₁ = p₀ − τḡ, where ḡ = Σᵢ wᵢ ∇U(q₀ + tᵢ(q₁−q₀)) and (tᵢ, wᵢ) are Gauss–Legendre nodes and weights on [0,1]
- p̄ = (p₀+p₁)/2

Substituting p̄ = p₀ − (τ/2)ḡ eliminates p:

- **Fixed-point map** (FPI and AA): G(q₁) = q₀ + τM⁻¹p₀ − (τ²/2)M⁻¹ḡ
- **M-scaled residual** (Newton): R(q₁) = M(q₁−q₀) − τp₀ + (τ²/2)ḡ
- **Jacobian-vector product:** v ↦ Mv + (τ²/2) Σᵢ wᵢtᵢ ∇²U(q_{tᵢ})v. This is symmetric, and positive definite when U is convex, so use CG; otherwise use GMRES. When both the Hessian and M are diagonal, the operator is diagonal, so a Jacobi preconditioner makes CG converge in 1 iteration. This replaces the hand-coded `solve2x2scalar` path.
- **Momentum recovery:** p₁ = p₀ − τḡ.

## Steps
1. **Branch and plan doc:**
   - Run `git switch -c v3` from main.
   - Save this plan verbatim as `docs/v3_plan.md`; the `docs/` folder is new. This is the first file written.
   - Before switching, on main, save the jaxopt AA golden result used by the "Anderson vs jaxopt" test.

2. **`datatypes.py`**:
   - `IntegratorConfig` changes:
     - `integrator: str = 'leapfrog'`, one of `leapfrog | avf`
     - `solver: str | None = None`, one of `newton_cg | newton_gmres | newton_dense | fpi | aa`
     - add `lin_tol=1e-8` and `lin_maxiter=50`
     - remove `gen_gauss` and `trajectory`
     - everything else stays
   - `gen_configs` stays.
   - Add `METHODS = {'LF': ('leapfrog', None), 'FPI': ('avf','fpi'), 'AA': ('avf','aa'), 'Newton': ('avf','newton_cg')}` and `config_for(method, **kw)`.
   - Delete the unused NamedTuples and the `QP` shims (D1). Add `SolveInfo(n_iter, resid_norm, converged)`.

3. **`solver.py`** (new; delete the `solvers.py` stub). Works on flat arrays only. Each solver uses `lax.while_loop` and returns `(x, SolveInfo)`.
   - `fpi`
   - `anderson`: masked ring buffers and a regularized Gram solve. Replaces jaxopt.
   - `newton_krylov(R, matvec_at, x0, ..., linsolve='cg'|'gmres', precond_at=None)`
   - `newton_dense`: debug only
   - `get_solver(config)`

4. **`target.py`** (rewrite: one Target type; all targets give log-densities, never pdfs):
   - **The type:** `Target(dim, logpdf, grad=None, hvp=None, hess_diag=None, sample=None, var_true=None, mode=None)`.
   - **Autodiff fallback:** `complete(t)` fills any missing pieces.
     - `grad` defaults to `jax.grad(logpdf)`.
     - `hvp(q, v)` defaults to `jax.jvp(grad, (q,), (v,))[1]`.
   - **Builders:** one per target family from the catalog below. Each supplies closed-form `grad` and `hvp`, plus `hess_diag` where the Hessian is diagonal.

5. **`integrator.py`** (rewrite):
   - **Mass operators:** `Mass(mv, inv_mv, sqrt_mv)` with builders `identity_mass`, `diag_mass` and `dense_mass` (Cholesky).
   - **`SeparableSystem.from_target(target, mass)`:** U = −logpdf, ∇U = −grad, ∇²U·v = −hvp. If `hess_diag` and M are both diagonal, it provides the Jacobi preconditioner. This replaces the Hamiltonian builders in `hamiltonian.py` (H1).
   - **Quadrature:** `gauss_legendre01(n_pts)` is the single home for the nodes (I4). `avf_gbar` and `avf_matvec` `vmap` over the nodes and call `target.hvp`.
   - **One-step functions:**
     - `leapfrog_step`: q-first drift–kick–drift (golden parity), 1 ∇U per step
     - `avf_step`: Euler predictor, then `get_solver`, then p₁ recovery
   - **`gen_integrator(sys, config)`:** the one trajectory builder.
     - Validates the pair: leapfrog with a solver, avf without a solver, or an unknown name raises `ValueError`.
     - Runs one `lax.scan`.
     - Handles `logdet` and `debug` in one place (I3).
   - **`logdet_dense`:** debug only. Implicit-function-theorem `slogdet` for avf, 0 for leapfrog.

6. **`sampler.py`** (rewrite):
   - `draw_momentum(qp, key, mass, constant_p)`: one function (S1)
   - `accept_reject`: unchanged
   - `gen_kernel(sys, config)`: one kernel (S2, S4). Carry is `[qp, ΔH, accepted]` (+ `logdet` on the output). ΔH is H* − H₀ for every method, which drops the HMC sign quirk.
   - `sample(sys, config, init, keys)`: the one sampler (S3)
   - `extract_positions` and `extract_energy` stay

7. **`ode.py`** (new, first pass). These are JAX ODE solvers, differentiable so the HVP fallback can go through them.
   - `ODE(rhs, n_states)`, where `rhs(t, y, args)` follows the diffrax convention.
   - `solve(ode, y0, ts, args, method='rk4'|'tsit5'|'strang', dt)` returns ys at ts.
     - `rk4`: fixed-step, written as a `scan` plus `fori_loop`.
     - `tsit5`: a wrapper around diffrax. diffrax is imported lazily, since it is not in `HMC-Research.yml`.
     - `strang`: generic half/full/half splitting for separable flows. Lifted from `gen_verlet_log_solve` in `scripts/lotka_volterra/lv_model.py`.

8. **`model.py`** (new, first pass): Stan-like model specification.
   - **Parameters:** `Param(name, shape=(), constraint=real() | positive() | interval(a,b))`. Each constraint has `constrain`, `unconstrain` and `log_jac` (identity, exp, and scaled logistic).
   - **Model:** `Model(params, data, log_prior(θ, data), log_lik(θ, data), generated=None)`. Here θ is a dict of constrained values.
   - **Compiling:** `model.to_target()` flattens the unconstrained φ. Its log-density is log_prior + log_lik + Σ log_jac, and it reuses `target.complete` for `grad` and `hvp`. Also `model.constrain(φ) -> dict` and `model.unconstrain(dict) -> φ`.
   - **Out of scope for the first pass:** vector constraints (simplex, Cholesky-correlation), a distribution library beyond `jax.scipy.stats`, and Stan-language parsing.

9. **Drop jaxopt now:**
   - **`integrator.py`:** the rewrite removes `from jaxopt import AndersonAcceleration`; `solver.anderson` replaces it.
   - **`scripts/lotka_volterra/benchmark_ess.py`:**
     - Line 20: remove the import.
     - Line 75: switch to `solver.anderson`, with the same `m`, `beta`, `tol` and `max_iter`.
     - Line 160: remove `'jaxopt'` from `package_versions`.

     This script also imports `gen_AVF_AA_T` and `gen_leapfrog`. The minimal port is to use `gen_integrator(sys, config_for('AA' | 'LF'))`.
   - **Nothing else imports jaxopt.** `HMC-Research.yml` doesn't list it, and `CHMC_notes.txt` mentions it only as history. The check: `grep -r jaxopt CHMC/ --include='*.py'` must come back empty.
10. **`hamiltonian.py`**: delete what `SeparableSystem` replaces (H1–H3). Keep `J_sym` only if a test needs it.

11. **Deferred:**
    - HMC gradient-call reductions: caching U(q₀), kick–drift–kick reusing the last gradient across steps and transitions, and a ∇U counter.
    - Porting tests, scripts and the `_plots.py` readers (X1–X3).
    - Porting the Lotka–Volterra script onto `model.py` (the parity test in Verification covers correctness).

## Target catalog: redundancy and HVP plan
**Families** (U = −log π):

| Family | Current copies (redundant) | ∇²U·v (closed form) | Diagonal? | v3 builder |
|---|---|---|---|---|
| Gaussian | `target.gen_gaussian` (pdf, then log), `hamiltonian.gaussian_hamiltonian` (39 files), `standard_hamiltonian`(gen_gaussian), plus `gen_perturb_mat`, `gen_2D_perturb_vals` and `max_τ` as helpers | Λv. For the tridiagonal `gen_perturb_mat`, this is an O(d) banded matvec with no dense Λ | only if Λ is diagonal | `gaussian(prec=None, cov=None, prec_mv=None)` plus `tridiag_prec(d, ε)`; keep `max_τ` |
| p-Gaussian (separable) | `hamiltonian.gen_p_gauss_hamiltonian` (Σq^β/β), `integrator.gen_gradH_gen_gauss`, `gen_jacH_gengauss`, `gen_AVF_jacF_diag` | (β−1)\|q\|^{β−2}⊙v | yes | `p_gauss(d, β)`, using \|q\| so odd β is safe |
| p-Gaussian (norm) | `target.gen_p_gauss_pdf`, −(Σq^β)^{1/β}. **This is a different density from the row above under the same name.** | Rank-1 plus diagonal, still O(d) | no | `p_gauss_norm(d, β)`; flagged to confirm if it's still used |
| p-chi | `target.gen_p_chi_pdf`, `timed_blocks_pchi.gen_ham_pchi` (gamma-logpdf form), `Sandbox/test_Fs.gen_ham_pchi`, `Sandbox/.../pchi_target` and `t_pchi`, plus `timed_blocks_pchi_plots.sample_pchi`. All of these are U = x^p/p − (d−1)log\|x\| + const | ((p−1)\|x\|^{p−2} + (d−1)/x²)⊙v | yes | `p_chi(d, p)` with `sample` and `mode` |
| Neal's funnel | `target.neals_funnel_logpdf` (10-d, σ=3 hard-coded), `NCC_SIAM_26/funnel.gen_funnel` (U, H_flat, gradH, sample, var_true), `funnel.gradU_funnel` (analytic) | Arrow-shaped: for v ↦ (a, b), [(1/σ² + ½e^{−y}‖x‖²)a − e^{−y}x·b ; −e^{−y}x·a + e^{−y}b], which is O(d) | no (arrow) | `funnel(dim, σ)` with `sample` and `var_true` |
| GMM (1-D components) | `hamiltonian.gen_ham_gmm_pdf` (weights, locs and scales hard-coded) | Autodiff per coordinate | yes (coordinatewise) | `gmm(weights, locs, scales)`, HVP by autodiff with `hess_diag` |
| Bananas (2-D) | `log_banana`, `log_bad_banana`, `bad_banana` (a pdf, and a different function from `log_bad_banana`) | Autodiff on a 2×2 Hessian, so no hand-coding is worth it | no | `banana(x0, y0, ρ)` and `banana_hmc(a, b, ρ)` (arXiv 1706.01435, eq. 35); delete `bad_banana` |
| 2-D test functions | `himmelblau`, `fourpeaks`. Both return pdfs, which loses precision through `standard_hamiltonian`'s log(pdf) | autodiff | no | `himmelblau()` and `fourpeaks()` as logpdfs |
| Lotka–Volterra | `scripts/lotka_volterra/lv_model.build_model`, `target.lotka_volterra` (a TODO stub) | Autodiff only, forward-over-reverse through the ODE solve | no | `model.py` + `ode.py`; remove the stub |

**Takeaways:**
- **Closed-form HVPs, O(d):** Gaussian, separable p-Gaussian, p-chi and funnel. These are also the high-dimension targets.
- **Diagonal Hessian, so the Jacobi preconditioner applies:** separable p-Gaussian, p-chi and GMM.
- **Autodiff is enough:** the 2-D targets and LV.

## Core DRY catalog (done in this pass)
| ID | Where | Redundancy | Fix |
|---|---|---|---|
| S1 | `sampler.py:20-75` | `draw_momentum` is defined twice | One function |
| S2 | `sampler.py:95-222` | `gen_hmc_kernel` and `gen_chmc_kernel` are about 80% identical | `gen_kernel` |
| S3 | `sampler.py:224-290` | `sampler`, `hmc_sampler`, `chmc_sampler` and `sample_one_run` are the same scan | `sample` |
| S4 | `sampler.py:171-183`, plus scripts' `gen_hmc_kernel if meth=='LF' else gen_chmc_kernel` | If-chain dispatch on integrator strings | `METHODS` plus dispatch tables |
| I1 | `integrator.py:21-160` | 5 leapfrog variants | `leapfrog_step` |
| I2 | `integrator.py:162-272, 337-361`, inside `gen_AVF_NewtonFPI_T` | Solver loops written inline 4 times | `solver.py` |
| I3 | `integrator.py:363-619` | The scan, logdet and debug return block is copied 3 times | `gen_integrator` |
| I4 | `integrator.py:274, 299, 447` | The quadrature nodes are built 3 times | `gauss_legendre01` |
| I5 | `integrator.py:468-553` | A hand-coded p-Gaussian Jacobian and 2×2 solve | HVP + Jacobi preconditioner |
| I6 | `integrator.py:162-261` | A separate midpoint path | Dropped |
| H1 | `hamiltonian.py:72-146` | 4 builders each re-implement the kinetic-energy branch | `SeparableSystem` + `Mass` |
| H2 | `hamiltonian.py:44-69`, `QP.symplectic` | `J_sym`, `J_sym_flat` and `QP.symplectic` duplicate each other; `qJ_sym` and `pJ_sym` are used only by dead code | Keep one or none |
| H3 | `hamiltonian.py:17-41, 163` | The `Hamiltonian` class is broken; `hamiltonian_from_flat` is deprecated | Delete |
| D1 | `datatypes.py` | `HamiltonianState`, `SamplerState` and `SamplerOutput` are unused; `IntegratorState` and the `to_array`, `from_array` and `from_qp` shims are legacy | Delete; add `SolveInfo` |

**Scripts (catalogued for a follow-up):**

| ID | Redundancy |
|---|---|
| X1 | `scripts/{neals,gmm,gen_gauss}/chmc_*_{LF,AA,FPI,Newton}.py`: one script per method. These should become one script with `--method` |
| X2 | 8 near-copies, about 210 lines each, of the timed-blocks loop (NCC_SIAM_26, banana, LV). `funnel_sw` vs `funnel_sw_det` differ by 2 lines. These should become one `timed_blocks` module |
| X3 | The `*_plots.py` readers are near-copies; `sw_path` is defined 4 times |

## Verification
Ask before running these, per CLAUDE.md. Add `CHMC/tests_v3.py` with these tests:
- **Target HVPs:** for every family, the closed-form `grad`, `hvp` and `hess_diag` match the autodiff versions at random points.
- **Matvec check:** `avf_matvec@v` equals `jacfwd(R)@v` on the p-Gaussian and the funnel.
- **Anderson vs jaxopt:** `solver.anderson` reaches the same fixed point as jaxopt `AndersonAcceleration` on one AVF step. Check this once, on main before jaxopt is removed, and save the result as a golden `.npy`.
- **Solver agreement:** all 5 solvers agree on one AVF step. On the p-Gaussian, Jacobi-preconditioned CG converges in 1 iteration.
- **Energy conservation:** on the β=4 p-Gaussian with `n_pts≥3`, |ΔH| is about the solver tolerance.
- **Leapfrog parity:** leapfrog matches `tests/data/lf_traj.npy`. LF `sample` reproduces `hmc_samples.npy` (with the ΔH sign flipped).
- **Validation:** `gen_kernel` raises for bad integrator/solver pairs.
- **Model parity:** an LV `Model` built from `model.py` + `ode.py` gives the same `to_target().logpdf(φ)` as `lv_model.build_model(...)[0](φ)` (verlet and tsit5). `ode.solve` rk4 vs tsit5 on LV agree to within tolerance.
- **Constraints:** each constraint satisfies unconstrain∘constrain = id, and `log_jac` matches the autodiff log|dθ/dφ|.

Run with `python -m pytest CHMC/tests_v3.py -q`.
