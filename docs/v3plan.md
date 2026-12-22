# v3: matrix-free integrators, decoupled solver, Schur-reduced Jacobians, minimal ODE/model layer

## Context
`v3` streamlines the HMC/CHMC core around separable Hamiltonians $H(q, p) = U(q) + \frac{1}{2} p^\top M^{-1} p$, splits out `integrator.py` and `solver.py`, replaces `QP` packing with a two-leaf `QP(qq, pp)`, rewrites `hamiltonian.py` around the separable Hamiltonian, migrates to clean PEP 8 + modern JAX/BlackJAX conventions, and establishes dynamic-JIT-ready boundaries so `v3.1` can add Stan's methodology (forward-mode ODE sensitivities, dual-averaging + mass-matrix warmup, NUTS/dynamic trajectories, stiff ODEs, and randomized Jacobian estimators) without another core rewrite.

Key architectural shifts:
- **Installable `chmc` package (`src/chmc/`):** See `docs/packaging_plan.md` for the standalone PyPA `src/` layout migration stripping `scripts/`, `pinnacles/`, `data/`, `tests/`, and `sandbox/` out of core `chmc`.
- **No `QP` concatenation:** Phase space is a two-leaf `QP(qq, pp)` NamedTuple (zero-copy `.qq` and `.pp` access for phase-space and Jacobian research, zero pack/slice overhead). `hamiltonian.py` holds the separable `Hamiltonian` (`UU`, `gradU`, `hvpU`, `diag_hessU`, `KK`, `gradK`) and the `Mass` pytrees; `solvers.py` and unused `constant_p` are deleted.
- **Matrix-free `dim`-dimensional position system:** Momentum is eliminated analytically from the implicit AVF step. Sampling never builds a `2*dim × 2*dim` Jacobian.
- **Schur-reduced `dim × dim` symmetric Jacobians & `logdet`:** Eliminating momentum reduces the `2*dim × 2*dim` phase-space Jacobian determinant identically to a ratio of two symmetric `dim × dim` HVP operators sharing the same quadrature nodes—cutting dense `logdet` cost by $8\times$, running in $O(\text{dim})$ on diagonal targets, short-circuiting to `0` for `n_pts = 1` (symplectic implicit midpoint), and exposing symmetric matvec hooks for future randomized `logdet`/trace estimators (SLQ / Hutch++).
- **One kernel and one sampler, dynamic-JIT-ready:** `config.integrator` (`'leapfrog'` or `'avf'`) and `config.solver` select the method. `Mass` is a JAX pytree and non-debug integration uses `jax.lax.fori_loop`, so `(tau, n_steps, mass)` can vary dynamically inside JIT in `v3.1` warmup with zero XLA recompilation. The potential `U0 = U(qq)` is cached in `ChainState` (halving forward ODE energy evaluations per transition while preserving exact golden trajectory parity), non-finite proposals are always rejected, and scalar solver diagnostics are aggregated per transition.
- **Minimal `ode.py` and `model.py`:** General-purpose fixed-step `rk4` + `DirectAdjoint` Diffrax `tsit5` (HVP-safe), and a minimal Stan-like constrained parameter layer compiling down to `Target`.

Core file layout on branch `v3` (under `src/chmc/` and `tests/` per `docs/packaging_plan.md`):
- **new:** `pyproject.toml`, `src/chmc/__init__.py`, `src/chmc/solver.py`, `src/chmc/model.py`, `src/chmc/ode.py`, `tests/test_v3.py`
- **rewritten:** `src/chmc/datatypes.py`, `src/chmc/target.py`, `src/chmc/hamiltonian.py`, `src/chmc/integrator.py`, `src/chmc/sampler.py`, `src/chmc/metrics.py`
- **deleted:** `solvers.py`

---

## Coding Style & JAX Conventions
All `v3` code follows PEP 8 and modern JAX (JEP 9263 / JAX 0.11+) + BlackJAX conventions by convention (no `[tool.ruff]` linter bloat in `pyproject.toml`):
- **Names follow the math, with one-letter symbols doubled (`>= 2` chars everywhere):**
  - Variables and fields: `qq, pp` (`qq0, pp0, qq1, pp1, qq_half`), `vv`, `xx, yy`, `GG` (fixed-point map G), `RR` (residual R), `XX` (sample matrix), `ti, wi` (quadrature nodes and weights), `gbar`, `H0, H_star, U0, U_star, delta_H`, `tau, horizon, n_steps, n_pts, aa_hist, aa_beta`, `dof, power`, `lo, hi`, `y0, ts, ys, hh, k1..k4`, `phi, theta`.
  - Functions are written like the expression: `UU`, `KK` (U and K), `gradU`, `gradK`, `gradH`, `hvpU`, `diag_hessU`. The `Hamiltonian` instance is `HH`, and `HH(qp)` is the total energy.
  - Identifiers are ASCII (`tau`, `beta`, `delta_H`, not `τ, β, ΔH`); Greek letters and equations go in docstrings and comments.
  - Never name anything `sys`, and don't replace math symbols with generic words (`pos`, `mom`, `pot`, `system`, `value`, `aux`).
- **Imports & package structure:** Top-of-file `from chmc.<module> import ...`; module-qualified JAX calls (`import jax`, `import jax.numpy as jnp`, `import jax.random as jr`, `import jax.scipy as jsp`, `from jax import Array`), never bare `from jax import grad, vmap, jit`.
- **Modern JAX & BlackJAX idioms:**
  - Factory functions use `build_*` + `init_*`: `build_integrator`, `build_kernel`, `build_configs`, `init_chain`.
  - Typed PRNG keys via `jr.key(seed)` (using `jr.wrap_key_data` only if loading old `uint32[2]` checkpoints) and pytree ops via `jax.tree.map` / `jax.tree.leaves`.
  - Never apply `@jax.jit` or `jax.config.update("jax_enable_x64", True)` inside library modules—keep both strictly at outer script/test entry points.
- **Typing, docstrings & validation:**
  - Python 3.10+ built-in generics (`tuple`, `Callable`, `float | None`) + `jax.Array` on public signatures and `NamedTuple`/dataclass fields (no `jaxtyping` dependency).
  - Each module starts with the header block (Description / `USE THE CORRECT ENVIRONMENT:  HMC-Research` / Author / Created / Last Modified / Version). Function docstrings state the equation being implemented and any non-obvious array shapes, without verbose `Args:/Returns:/Raises:` boilerplate; short step comments (`# half step position`) and shape comments (`# (n_pts, dim)`) are welcome.
  - Prefer one readable loop per algorithm over generic layers (dispatch classes, callback-driven loops, positional result tuples).
  - Minimal validation: keep genuine config-dispatch guards (e.g., invalid `(integrator, solver)` combinations in `build_integrator`), avoiding defensive exception-handling clutter.
  - Clean PEP 8 layout: 88–100 char lines, leading zeros (`0.05`), no semicolon chains or inline `if cond: return ...` one-liners.

---

### The Position System and Schur-Reduced Jacobian
For separable $H(q, p) = U(q) + \frac{1}{2} p^\top M^{-1} p$, one AVF step with Gauss–Legendre nodes and weights $(t_i, w_i)_{i=1}^{n_{\text{pts}}}$ on $[0, 1]$ satisfies:
- $q_1 = q_0 + \tau M^{-1} \bar{p}$, $\quad \bar{p} = \frac{1}{2}(p_0 + p_1)$
- $p_1 = p_0 - \tau \bar{g}(q_0, q_1)$, $\quad \bar{g}(q_0, q_1) = \sum_i w_i \nabla U\big((1 - t_i) q_0 + t_i q_1\big)$

`n_pts = 1` ($t_1 = \tfrac{1}{2}, w_1 = 1$) **is** symplectic implicit midpoint, eliminating the separate midpoint codepath.

Substituting $\bar{p} = p_0 - \frac{\tau}{2}\bar{g}$ eliminates $p_1$:
- **Predictor:** $q_1^{(0)} = q_0 + \tau M^{-1} p_0$ (zero extra $\nabla U$ evaluations)
- **Fixed-point map (`fpi`, `aa`):** $G(q_1) = q_0 + \tau M^{-1} p_0 - \frac{\tau^2}{2} M^{-1} \bar{g}(q_0, q_1)$
- **$M$-scaled residual (`newton_*`):** $R(q_1) = M(q_1 - q_0) - \tau p_0 + \frac{\tau^2}{2} \bar{g}(q_0, q_1) = 0$
- **Symmetric HVP operators:** With $H_1 = \sum_i w_i t_i \nabla^2 U(q_{t_i})$ and $H_0 = \sum_i w_i (1 - t_i) \nabla^2 U(q_{t_i})$, the Newton operator $J_1 v = \big(M + \frac{\tau^2}{2} H_1\big) v$ is symmetric (and SPD when $U$ is convex or $\tau$ is small): use `cg` when SPD, `gmres` when indefinite, or `newton_dense` (`jax.vmap(jac)(jnp.eye(dim))` + symmetric solve) for small-`dim` ODEs. When both $\nabla^2 U$ and $M$ are diagonal, Jacobi-preconditioned CG converges in 1 iteration.
- **Exact Schur-reduced phase-space Jacobian determinant:**
  $$\det \frac{\partial(q_1, p_1)}{\partial(q_0, p_0)} = \frac{\det\big(M + \frac{\tau^2}{2} H_0\big)}{\det\big(M + \frac{\tau^2}{2} H_1\big)}.$$
  - `leapfrog` and `avf` with `n_pts = 1` ($H_0 = H_1$): $\log|\det J| = 0$ identically.
  - Diagonal $\nabla^2 U$ and diagonal/identity $M$: exact $O(\text{dim})$ sum $\sum \log|d_0| - \sum \log|d_1|$.
  - General case: `slogdet` on the two `dim × dim` symmetric operators assembled via `jax.vmap` over `jnp.eye(dim)` ($8\times$ fewer FLOPs and $4\times$ less memory than `2*dim × 2*dim` `jacfwd`), exposing the matvecs $J_0, J_1$ (`avf_jac`) directly for future randomized SLQ / Hutch++ estimators.
- **Momentum recovery:** $p_1 = p_0 - \tau \bar{g}(q_0, q_1)$.

---

## Steps

1. **Branch, package setup, and golden baseline:**
   - Work on branch `v3` with this plan at `docs/v3plan.md`.
   - Follow `docs/packaging_plan.md` to set up `pyproject.toml` and `src/chmc/__init__.py`, and install editable (`pip install --no-build-isolation --no-deps -e .`) in `HMC-Research`.
   - Before removing `jaxopt`, ask before running JAX (per `CLAUDE.md`) and capture a golden `.npy` fixed-point result from `jaxopt.AndersonAcceleration` on one AVF step for `tests/test_v3.py`.

2. **`CHMC/datatypes.py` (rewrite):**
   - **Drop `QP`, `constant_p`, and unused legacy NamedTuples** (`HamiltonianState`, `IntegratorState`, `SamplerState`, `SamplerOutput`).
   - **Core state & diagnostic NamedTuples:**
     - `QP(qq, pp)` with `.dim` returning `pp.shape[-1]`
     - `SolveInfo(n_iter, resid_norm, converged)`
     - `IntegratorInfo(total_iters, max_resid, all_converged, logdet)` (`debug=False`)
     - `DebugInfo(traj, step_info, logdet, step_logdets, step_signs)` (`debug=True`)
     - `ChainState(qp, U0)` holding `qp: QP` and cached `U0 = U(qp.qq)`
     - `SampleRecord(qp, delta_H, accepted, finite, logdet, total_iters, max_resid, all_converged)`
   - **`IntegratorConfig`:**
     - `tau: float`, `horizon: float`, `n_steps: int`
     - `integrator: str = 'leapfrog'` (`'leapfrog' | 'avf'`)
     - `solver: str | None = None` (`'fpi' | 'aa' | 'newton_cg' | 'newton_gmres' | 'newton_dense'`)
     - `tol: float = 1e-2`, `max_iter: int = 3`, `lin_tol: float = 1e-8`, `lin_max_iter: int = 50`
     - `aa_hist: int = 5`, `aa_beta: float = 1.0`, `n_pts: int = 4`
     - `logdet: bool = False`, `debug: bool = False`, `reject_unconverged: bool = True`
     - `residual_norm: str | None = None` (`'position' | 'scaled' | 'mass'`; required unless M = I)
   - `build_configs(taus, horizons, **kw)`: sets `n_steps = int(round(horizon / tau))` and `horizon = n_steps * float(tau)`.
   - `METHODS = {'LF': ('leapfrog', None), 'FPI': ('avf', 'fpi'), 'AA': ('avf', 'aa'), 'Newton': ('avf', 'newton_cg'), 'NewtonGMRES': ('avf', 'newton_gmres'), 'NewtonDense': ('avf', 'newton_dense')}` and `config_for(method, **kw)`.

3. **`CHMC/solver.py` (new; delete `CHMC/solvers.py`):**
   - Operates on flat `(dim,)` arrays. Each solver is one `jax.lax.while_loop` over an `Iterate(xx, GG, RR, resid_norm, extra)`: the caller's `at(xx)` evaluates $\bar{g}$ once and returns the fixed-point map `GG` or the residual `RR`, the true stopping error, and `extra` ($\bar{g}$, reused for the momentum), so convergence checks never double-evaluate $\bar{g}$. Each returns `(last Iterate, SolveInfo(n_iter, resid_norm, converged))`:
     - `fpi(at, xx0, tol, max_iter)`
     - `anderson(at, xx0, aa_hist, aa_beta, tol, max_iter, reg=1e-10)`: masked ring buffers + regularized Gram solve; replaces `jaxopt`.
     - `newton(at, jac_at, xx0, tol, max_iter, linsolve='cg'|'gmres'|'dense', lin_tol=1e-8, lin_max_iter=50, precond_at=None)`. `'dense'` assembles the symmetric `JJ = jax.vmap(jac_at(xx))(jnp.eye(dim))` and solves via `jsp.linalg.solve(JJ, RR, assume_a='sym')`, first-class for low-dimensional ODE posteriors (`dim <= 50`).
     - `avf_step` picks the solver from `config.solver`; there is no separate dispatch object.

4. **`CHMC/target.py` (rewrite):**
   - **Type:** `Target(dim, logpdf, grad=None, hvp=None, diag_hess=None, sample=None, var_true=None, mode=None)`.
   - **Autodiff fallback (`v3`):** `fill_derivatives(target)` fills `grad = jax.grad(logpdf)` and `hvp = lambda qq, vv: jax.jvp(grad, (qq,), (vv,))[1]`.
   - **Active target catalog (6 paper families; 4 unused targets dropped):**
     - `gaussian(dim=None, prec=None, cov=None, prec_dot=None)`, `tridiag_prec(dim, eps)`, `max_tau(prec)`
     - `p_gauss(dim, beta)` (separable $\sum |q|^\beta / \beta$, closed-form `grad`, `hvp`, `diag_hess`)
     - `p_chi(dof, power)` (`dim=1`, closed-form `grad`, `hvp`, `diag_hess`, `sample`, `mode`)
     - `funnel(dim=10, sigma=3.0)` (closed-form $O(\text{dim})$ arrow `grad`, `hvp`, `sample`, `var_true`)
     - `gmm(weights, locs, scales)` (coordinatewise `diag_hess` + autodiff)
     - `banana(x0=3.0, y0=3.0, rho=0.9)` (autodiff + exact closed-form `sample` and `mode`)
     - *Dropped:* `p_gauss_norm`, `bad_banana` / `log_bad_banana`, `himmelblau`, `fourpeaks`, `lotka_volterra` stub.

5. **`hamiltonian.py` and `integrator.py` (rewrite):**
   - **Dynamic-ready `Mass` pytrees (`hamiltonian.py`):** Registered frozen dataclasses `IdentityMass()`, `DiagMass(diag)`, `DenseMass(chol)` with builders `identity_mass()`, `diag_mass(diag)`, `dense_mass(MM)`. Each provides `.dot(vv)` = M vv, `.inv_dot(vv)` = M⁻¹ vv, `.sqrt_dot(zz)` = L zz with L Lᵀ = M, and `.diag_M` (`1.0`, `diag`, or `None`).
   - **`Hamiltonian.from_target(target, mass=IdentityMass())` (`hamiltonian.py`):**
     - `UU(qq) = -logpdf(qq)`, `gradU(qq) = -grad(qq)`, `hvpU(qq, vv) = -hvp(qq, vv)`, `diag_hessU`, and `mass`
     - `KK(pp)` = ½ pᵀ M⁻¹ p, `gradK(pp)` = M⁻¹ p, and `HH(qp)` = U(q) + K(p)
     - `avf_step` uses a Jacobi diagonal preconditioner when `diag_hessU is not None` and `mass.diag_M is not None`.
   - **Quadrature & symmetric HVP operators:**
     - `gauss_legendre(n_pts) -> (ti, wi)`
     - `avf_gbar(HH, qq0, qq1, ti, wi)` and `avf_jac(HH, tau, qq0, qq1, ti, ci)` (`ci = wi * ti` for $H_1$, `wi * (1.0 - ti)` for $H_0$).
     - `avf_logdet(HH, tau, qq0, qq1, ti, wi)`: `(0.0, 1.0)` when `n_pts == 1`; $O(\text{dim})$ exact diagonal sum when diagonal; otherwise symmetric `dim × dim` `slogdet` via `jax.vmap` over `jnp.eye(dim)`.
   - **Step & trajectory builders:**
     - `leapfrog_step(HH, qp, tau)` (position-first drift–kick–drift for golden parity; 1 `gradU` call per step)
     - `avf_step(HH, qp, tau, config)` (solver, quadrature, `logdet` and `residual_norm` all come from `config`)
     - `build_integrator(HH, config)`: validates `(config.integrator, config.solver)` pairs; returned `integrate(qp, tau=None, n_steps=None, mass=None)` uses `jax.lax.fori_loop` when `config.debug=False` returning `(QP, IntegratorInfo)` and `jax.lax.scan` when `config.debug=True` returning `(QP, DebugInfo)`. A given `mass` replaces `HH.mass` for that call.

6. **`CHMC/sampler.py` (rewrite):**
   - `draw_momentum(qq, key, mass) -> pp`
   - `accept_reject(delta_H, key, logdet=0.0, valid=True) -> bool`
   - `init_chain(HH, init) -> ChainState`: accepts an initial `qq` array, a `QP` or a `ChainState`, and evaluates `U0 = HH.UU(qq)` once.
   - `build_kernel(HH, config)`:
     - Carry is `ChainState(qp, U0)`; caches `U0` across transitions (1 `UU(qq)` evaluation per transition instead of 2).
     - Uniform energy difference: `delta_H = H_star - H0`.
     - Validity guard: rejects any proposal with non-finite `(qq, pp, U_star, delta_H, logdet)` and optionally unconverged steps when `config.reject_unconverged=True`.
     - Emits `(ChainState, SampleRecord)`.
   - `sample(HH, config, init, keys) -> SampleRecord`, plus `extract_positions`, `extract_momenta`, `extract_energy`.

7. **`CHMC/ode.py` (new):**
   - `ODE(rhs, n_states)` where `rhs(ti, yi, args)` follows the Diffrax positional convention.
   - `solve(ode, y0, ts, args, method='rk4'|'tsit5', dt)` returning `ys` at `ts`:
     - `rk4`: outer `jax.lax.scan` over `[ts[idx], ts[idx + 1]]` with a static-length inner `jax.lax.scan` (`n_sub = max(1, ceil(max_gap / dt))`, step `dt_sub = (t1 - t0) / n_sub`) so equal and unequal observation times differentiate cleanly under `jax.grad` and `jax.jvp(jax.grad)`.
     - `tsit5`: lazy `diffrax` import using `diffeqsolve(..., Tsit5(), dt0=dt, saveat=SaveAt(ts=ts), adjoint=DirectAdjoint())` so forward-over-reverse HVPs work without `RecursiveCheckpointAdjoint` errors.
     - Log-space Verlet/Strang stays in `CHMC/scripts/lotka_volterra/lv_model.py`.

8. **`CHMC/model.py` (new):**
   - Constraints `real()`, `positive()`, `interval(lo, hi)` with `constrain(phi)`, `unconstrain(theta)`, `log_jac(phi)`.
   - `Param(name, shape=(), constraint=real())` and `Model(params, data, log_prior, log_lik, generated=None)` where `theta` is a `dict[str, Array]`.
   - `model.to_target()`, `model.constrain(phi) -> dict`, and `model.unconstrain(theta) -> phi`.

9. **Drop `jaxopt` and streamline `benchmark_ess.py`:**
   - Remove `jaxopt` imports/version metadata from `integrator.py` and `CHMC/scripts/lotka_volterra/benchmark_ess.py`.
   - Port `benchmark_ess.py` onto `chmc` (`Hamiltonian`, `config_for`, `build_kernel`, `init_chain`), deleting its custom `make_kernel` finite-guard wrapper and duplicate `probe()` loop.
   - Confirm `grep -r jaxopt CHMC/ --include='*.py'` returns empty.

---

## `v3.1` Open Hooks (Stan Competitiveness & Randomized Jacobian Roadmap)
1. **Forward-mode ODE sensitivities & KDK gradient caching:** Add `ad='forward' | 'reverse'` + `value_and_grad` to `fill_derivatives` (recovering the $2\times$ forward-mode RK4 speedup in `docs/benchmark_report.md`) and optional kick–drift–kick `gradU` caching in `ChainState`.
2. **Native Stan windowed warmup:** Dual-averaging step-size adaptation and Welford diagonal/dense `Mass` estimation driving `integrate(state, tau=tau_step, n_steps=n_step, mass=mass_win)` inside JIT with zero recompilations.
3. **Dynamic trajectories & multi-chain execution:** Jittered-length HMC / NUTS and 4-thread multi-chain runner (`sample_chains(..., parallel='threads' | 'vmap')`).
4. **Adaptive & stiff ODEs:** `PIDController(rtol, atol)` and implicit stiff `kvaerno5` (`ode_bdf` parity) in `ode.py`.
5. **Randomized Jacobian / `logdet` approximations:** Plug Stochastic Lanczos Quadrature (SLQ) or paired Hutch++ probes directly into `avf_jac` for $(H_0, H_1)$ to estimate $\log|\det A_0| - \log|\det A_1|$ in $O(k \cdot \text{dim})$.

---

## Verification
Ask before running JAX tests, per `CLAUDE.md`. Implement `CHMC/tests_v3.py` covering:
- **Target derivatives:** closed-form `grad`, `hvp`, and `diag_hess` match autodiff across all 6 target families; `banana` and `p_chi` samplers match moments/modes.
- **Schur matvec & `logdet` parity:** `avf_jac` matches `jax.jacfwd(R) @ vv` on `p_gauss` and `funnel`; Schur-reduced `dim × dim` (and $O(\text{dim})$ diagonal) `avf_logdet` matches full `2*dim × 2*dim` phase-space `slogdet(jax.jacfwd(step))` to machine precision, and equals `0.0` for `n_pts = 1`.
- **Anderson vs `jaxopt`:** `solver.anderson` matches the golden `jaxopt.AndersonAcceleration` fixed point on an AVF step.
- **Solver agreement:** all 5 solvers (`fpi`, `aa`, `newton_cg`, `newton_gmres`, `newton_dense`) reach the same AVF step within `tol`; Jacobi-preconditioned `newton_cg` converges in 1 linear iteration on `p_gauss`.
- **Energy conservation:** on `beta = 4` `p_gauss` with `n_pts >= 3`, `|delta_H|` is bounded by solver tolerance.
- **Leapfrog & HMC golden parity:** `leapfrog` matches `CHMC/tests/data/lf_traj.npy`, and `sample` with `'LF'` reproduces `CHMC/tests/data/hmc_samples.npy` (with unified `delta_H = H_star - H0` and `U0` carry-caching active).
- **Validation & guards:** `build_integrator` raises `ValueError` on invalid `(integrator, solver)` pairs; `build_kernel` rejects non-finite proposals (and unconverged steps when `reject_unconverged=True`).
- **ODE & Model parity:** an LV `Model` built with `model.py` + `ode.py` (`rk4` and `tsit5` with `DirectAdjoint`) matches `lv_model.build_model(...)[0](phi)` and supports non-crashing `target.hvp(phi, vv)` on both equal and unequal observation times `ts`.
- **Constraints:** `unconstrain(constrain(phi)) == phi` and `log_jac(phi)` matches autodiff $\log|\det \partial\theta/\partial\phi|$ for `real`, `positive`, and `interval`.

Run with `python -m pytest CHMC/tests_v3.py -q`.
