# v3: matrix-free integrators, decoupled solver, Schur-reduced Jacobians, minimal ODE/model layer

## Context
`v3` streamlines the HMC/CHMC core around separable Hamiltonians $H(q, p) = U(q) + \frac{1}{2} p^\top M^{-1} p$, splits out `integrator.py` and `solver.py`, drops `QP` packing and `hamiltonian.py`, migrates to clean PEP 8 + modern JAX/BlackJAX conventions, and establishes dynamic-JIT-ready boundaries so `v3.1` can add Stan's methodology (forward-mode ODE sensitivities, dual-averaging + mass-matrix warmup, NUTS/dynamic trajectories, stiff ODEs, and randomized Jacobian estimators) without another core rewrite.

Key architectural shifts:
- **Installable `chmc` package (`src/chmc/`):** See `docs/packaging_plan.md` for the standalone PyPA `src/` layout migration stripping `scripts/`, `pinnacles/`, `data/`, `tests/`, and `sandbox/` out of core `chmc`.
- **No `QP` concatenation or `hamiltonian.py`:** Phase space is a two-leaf `PhaseState(pos, mom)` NamedTuple (zero-copy `.pos` and `.mom` access for phase-space and Jacobian research, zero pack/slice overhead). `hamiltonian.py`, `solvers.py`, and unused `constant_p` are deleted.
- **Matrix-free `dim`-dimensional position system:** Momentum is eliminated analytically from the implicit AVF step. Sampling never builds a `2*dim × 2*dim` Jacobian.
- **Schur-reduced `dim × dim` symmetric Jacobians & `logdet`:** Eliminating momentum reduces the `2*dim × 2*dim` phase-space Jacobian determinant identically to a ratio of two symmetric `dim × dim` HVP operators sharing the same quadrature nodes—cutting dense `logdet` cost by $8\times$, running in $O(\text{dim})$ on diagonal targets, short-circuiting to `0` for `n_pts = 1` (symplectic implicit midpoint), and exposing symmetric matvec hooks for future randomized `logdet`/trace estimators (SLQ / Hutch++).
- **One kernel and one sampler, dynamic-JIT-ready:** `config.integrator` (`'leapfrog'` or `'avf'`) and `config.solver` select the method. `Mass` is a JAX pytree and non-debug integration uses `jax.lax.fori_loop`, so `(tau, n_steps, mass)` can vary dynamically inside JIT in `v3.1` warmup with zero XLA recompilation. Scalar potential `pot = U(pos)` is cached in `ChainCarry` (halving forward ODE energy evaluations per transition while preserving exact golden trajectory parity), non-finite proposals are always rejected, and scalar solver diagnostics are aggregated per transition.
- **Minimal `ode.py` and `model.py`:** General-purpose fixed-step `rk4` + `DirectAdjoint` Diffrax `tsit5` (HVP-safe), and a minimal Stan-like constrained parameter layer compiling down to `Target`.

Core file layout on branch `v3` (under `src/chmc/` and `tests/` per `docs/packaging_plan.md`):
- **new:** `pyproject.toml`, `src/chmc/__init__.py`, `src/chmc/solver.py`, `src/chmc/model.py`, `src/chmc/ode.py`, `tests/test_v3.py`
- **rewritten:** `src/chmc/datatypes.py`, `src/chmc/target.py`, `src/chmc/integrator.py`, `src/chmc/sampler.py`, `src/chmc/metrics.py`
- **deleted:** `hamiltonian.py`, `solvers.py`

---

## Coding Style & JAX Conventions
All `v3` code follows PEP 8 and modern JAX (JEP 9263 / JAX 0.11+) + BlackJAX conventions by convention (no `[tool.ruff]` linter bloat in `pyproject.toml`):
- **Pure ASCII `snake_case` & no single-letter variables (`>= 2` chars everywhere):**
  - Use concise math stems: `pos, mom` (`pos0, mom0, pos1, mom1`), `pot, grad_pot, hvp_pot, hess_diag_pot, kin`, `delta_h`, `tau, horizon, n_steps, n_pts, aa_hist, aa_beta`, `dof, power`, `lo, hi`, `fp_fn, res_fn, vec, dx`, `ti, yi, y0, ts, ys, dt`, `phi, theta`.
  - No Unicode identifiers (`τ, β, σ, ΔH`) and no uppercase parameter/variable names (`T, N, G, R, AA_m`).
- **Imports & package structure:** Top-of-file `from chmc.<module> import ...`; module-qualified JAX calls (`import jax`, `import jax.numpy as jnp`, `import jax.random as jr`, `import jax.scipy as jsp`, `from jax import Array`), never bare `from jax import grad, vmap, jit`.
- **Modern JAX & BlackJAX idioms:**
  - Factory functions use `build_*` + `init_*`: `build_integrator`, `build_kernel`, `build_configs`, `init_chain`.
  - Typed PRNG keys via `jr.key(seed)` (using `jr.wrap_key_data` only if loading old `uint32[2]` checkpoints) and pytree ops via `jax.tree.map` / `jax.tree.leaves`.
  - Never apply `@jax.jit` or `jax.config.update("jax_enable_x64", True)` inside library modules—keep both strictly at outer script/test entry points.
- **Typing, docstrings & validation:**
  - Python 3.10+ built-in generics (`tuple`, `Callable`, `float | None`) + `jax.Array` on public signatures and `NamedTuple`/dataclass fields (no `jaxtyping` dependency).
  - 1-line PEP 257 module docstrings (Git tracks author/dates) and clear 1–3 line function descriptions stating what the function computes (equations + non-obvious array shapes), without verbose `Args:/Returns:/Raises:` boilerplate.
  - Minimal validation: keep genuine config-dispatch guards (e.g., invalid `(integrator, solver)` combinations in `build_integrator`), avoiding defensive exception-handling clutter.
  - Clean PEP 8 layout: 88–100 char lines, leading zeros (`0.05`), no semicolon chains or inline `if cond: return ...` one-liners.

---

### The Position System and Schur-Reduced Jacobian
For separable $H(\text{pos}, \text{mom}) = U(\text{pos}) + \frac{1}{2} \text{mom}^\top M^{-1} \text{mom}$, one AVF step with Gauss–Legendre nodes and weights $(t_i, w_i)_{i=1}^{n_{\text{pts}}}$ on $[0, 1]$ satisfies:
- $\text{pos}_1 = \text{pos}_0 + \tau M^{-1} \overline{\text{mom}}$, $\quad \overline{\text{mom}} = \frac{1}{2}(\text{mom}_0 + \text{mom}_1)$
- $\text{mom}_1 = \text{mom}_0 - \tau \bar{g}(\text{pos}_0, \text{pos}_1)$, $\quad \bar{g}(\text{pos}_0, \text{pos}_1) = \sum_i w_i \nabla U\big((1 - t_i)\text{pos}_0 + t_i\text{pos}_1\big)$

`n_pts = 1` ($t_1 = \tfrac{1}{2}, w_1 = 1$) **is** symplectic implicit midpoint, eliminating the separate midpoint codepath.

Substituting $\overline{\text{mom}} = \text{mom}_0 - \frac{\tau}{2}\bar{g}$ eliminates $\text{mom}_1$:
- **Predictor:** $\text{pos}_1^{(0)} = \text{pos}_0 + \tau M^{-1} \text{mom}_0$ (zero extra $\nabla U$ evaluations)
- **Fixed-point map (`fpi`, `aa`):** $\text{fp\_fn}(\text{pos}_1) = \text{pos}_0 + \tau M^{-1} \text{mom}_0 - \frac{\tau^2}{2} M^{-1} \bar{g}(\text{pos}_0, \text{pos}_1)$
- **$M$-scaled residual (`newton_*`):** $\text{res\_fn}(\text{pos}_1) = M(\text{pos}_1 - \text{pos}_0) - \tau \text{mom}_0 + \frac{\tau^2}{2} \bar{g}(\text{pos}_0, \text{pos}_1) = 0$
- **Symmetric HVP operators:** With $H_1 = \sum_i w_i t_i \nabla^2 U(\text{pos}_{t_i})$ and $H_0 = \sum_i w_i (1 - t_i) \nabla^2 U(\text{pos}_{t_i})$, the Newton operator $\text{matvec}_1(\text{vec}) = \big(M + \frac{\tau^2}{2} H_1\big)\text{vec}$ is symmetric (and SPD when $U$ is convex or $\tau$ is small): use `cg` when SPD, `gmres` when indefinite, or `newton_dense` (`jax.vmap(matvec_1)(jnp.eye(dim))` + symmetric solve) for small-`dim` ODEs. When both $\nabla^2 U$ and $M$ are diagonal, Jacobi-preconditioned CG converges in 1 iteration.
- **Exact Schur-reduced phase-space Jacobian determinant:**
  $$\det \frac{\partial(\text{pos}_1, \text{mom}_1)}{\partial(\text{pos}_0, \text{mom}_0)} = \frac{\det\big(M + \frac{\tau^2}{2} H_0\big)}{\det\big(M + \frac{\tau^2}{2} H_1\big)}.$$
  - `leapfrog` and `avf` with `n_pts = 1` ($H_0 = H_1$): $\log|\det J| = 0$ identically.
  - Diagonal $\nabla^2 U$ and diagonal/identity $M$: exact $O(\text{dim})$ sum $\sum \log|d_0| - \sum \log|d_1|$.
  - General case: `slogdet` on the two `dim × dim` symmetric operators assembled via `jax.vmap` over `jnp.eye(dim)` ($8\times$ fewer FLOPs and $4\times$ less memory than `2*dim × 2*dim` `jacfwd`), exposing `(matvec_0, matvec_1)` directly for future randomized SLQ / Hutch++ estimators.
- **Momentum recovery:** $\text{mom}_1 = \text{mom}_0 - \tau \bar{g}(\text{pos}_0, \text{pos}_1)$.

---

## Steps

1. **Branch, package setup, and golden baseline:**
   - Work on branch `v3` with this plan at `docs/v3plan.md`.
   - Follow `docs/packaging_plan.md` to set up `pyproject.toml` and `src/chmc/__init__.py`, and install editable (`pip install --no-build-isolation --no-deps -e .`) in `HMC-Research`.
   - Before removing `jaxopt`, ask before running JAX (per `CLAUDE.md`) and capture a golden `.npy` fixed-point result from `jaxopt.AndersonAcceleration` on one AVF step for `tests/test_v3.py`.

2. **`CHMC/datatypes.py` (rewrite):**
   - **Drop `QP`, `constant_p`, and unused legacy NamedTuples** (`HamiltonianState`, `IntegratorState`, `SamplerState`, `SamplerOutput`).
   - **Core state & diagnostic NamedTuples:**
     - `PhaseState(pos, mom)` with `.dim` returning `pos.shape[-1]`
     - `SolveInfo(n_iter, resid_norm, converged)`
     - `IntegInfo(total_iters, max_resid, all_converged, logdet)` (`debug=False`)
     - `DebugInfo(traj, step_info, logdet, step_logdets, step_signs)` (`debug=True`)
     - `ChainCarry(state, pot)` holding `state: PhaseState` and cached `pot = U(state.pos)`
     - `SampleRecord(state, delta_h, accepted, finite, logdet, total_iters, max_resid, all_converged)`
   - **`IntegratorConfig`:**
     - `tau: float`, `horizon: float`, `n_steps: int`
     - `integrator: str = 'leapfrog'` (`'leapfrog' | 'avf'`)
     - `solver: str | None = None` (`'fpi' | 'aa' | 'newton_cg' | 'newton_gmres' | 'newton_dense'`)
     - `tol: float = 1e-2`, `max_iter: int = 3`, `lin_tol: float = 1e-8`, `lin_max_iter: int = 50`
     - `aa_hist: int = 5`, `aa_beta: float = 1.0`, `n_pts: int = 4`
     - `logdet: bool = False`, `debug: bool = False`, `reject_unconverged: bool = False`
   - `build_configs(taus, horizons, **kw)`: sets `n_steps = int(round(horizon / tau))` and `horizon = n_steps * float(tau)`.
   - `METHODS = {'LF': ('leapfrog', None), 'FPI': ('avf', 'fpi'), 'AA': ('avf', 'aa'), 'Newton': ('avf', 'newton_cg'), 'NewtonGMRES': ('avf', 'newton_gmres'), 'NewtonDense': ('avf', 'newton_dense')}` and `config_for(method, **kw)`.

3. **`CHMC/solver.py` (new; delete `CHMC/solvers.py`):**
   - Operates on flat `(dim,)` arrays. Each solver uses `jax.lax.while_loop`, carries the latest map/residual evaluation in the loop state so convergence checks never double-evaluate $\bar{g}$, measures true residual norm consistently, and returns `(sol, SolveInfo(n_iter, resid_norm, converged))`:
     - `fpi(fp_fn, x0, tol, max_iter)`
     - `anderson(fp_fn, x0, aa_hist, aa_beta, tol, max_iter, reg=1e-10)`: masked ring buffers + regularized Gram solve; replaces `jaxopt`.
     - `newton_krylov(res_fn, matvec_at, x0, tol, max_iter, linsolve='cg'|'gmres', lin_tol=1e-8, lin_max_iter=50, precond_at=None)`
     - `newton_dense(res_fn, matvec_at, x0, tol, max_iter)`: assembles symmetric `jac = jax.vmap(matvec_at(xt))(jnp.eye(dim))` and solves via `jsp.linalg.solve(jac, res, assume_a='sym')`. First-class solver for low-dimensional ODE posteriors (`dim <= 50`).
     - `get_solver(config)`

4. **`CHMC/target.py` (rewrite):**
   - **Type:** `Target(dim, logpdf, grad=None, hvp=None, hess_diag=None, sample=None, var_true=None, mode=None)`.
   - **Autodiff fallback (`v3`):** `complete(target)` fills `grad = jax.grad(logpdf)` and `hvp = lambda pos, vec: jax.jvp(grad, (pos,), (vec,))[1]`.
   - **Active target catalog (6 paper families; 4 unused targets dropped):**
     - `gaussian(dim=None, prec=None, cov=None, prec_mv=None)`, `tridiag_prec(dim, eps)`, `max_tau(mat)`
     - `p_gauss(dim, beta)` (separable $\sum |\text{pos}|^\beta / \beta$, closed-form `grad`, `hvp`, `hess_diag`)
     - `p_chi(dof, power)` (`dim=1`, closed-form `grad`, `hvp`, `hess_diag`, `sample`, `mode`)
     - `funnel(dim=10, sigma=3.0)` (closed-form $O(\text{dim})$ arrow `grad`, `hvp`, `sample`, `var_true`)
     - `gmm(weights, locs, scales)` (coordinatewise `hess_diag` + autodiff)
     - `banana(x0=3.0, y0=3.0, rho=0.9)` (autodiff + exact closed-form `sample` and `mode`)
     - *Dropped:* `p_gauss_norm`, `bad_banana` / `log_bad_banana`, `himmelblau`, `fourpeaks`, `lotka_volterra` stub.

5. **`CHMC/integrator.py` (rewrite; delete `CHMC/hamiltonian.py`):**
   - **Dynamic-ready `Mass` pytrees:** Registered frozen dataclasses `IdentityMass()`, `DiagMass(diag)`, `DenseMass(chol)` with builders `identity_mass()`, `diag_mass(diag)`, `dense_mass(mat)`. Each provides `.mv(vec)`, `.inv_mv(vec)`, `.sqrt_mv(std_norm)`, and `.diag_vec` (`1.0`, `diag`, or `None`).
   - **`SeparableSystem.from_target(target, mass=identity_mass())`:**
     - `pot(pos) = -logpdf(pos)`, `grad_pot(pos) = -grad(pos)`, `hvp_pot(pos, vec) = -hvp(pos, vec)`, `hess_diag_pot`
     - `kinetic(mom, mass)` and `energy(state, mass)`
     - Supplies Jacobi diagonal preconditioner when `hess_diag_pot is not None` and `mass.diag_vec is not None`.
   - **Quadrature & symmetric HVP operators:**
     - `gauss_legendre01(n_pts) -> (nodes, weights)`
     - `avf_gbar(sys, pos0, pos1, nodes, weights)` and `avf_matvec(sys, mass, tau, pos0, pos1, nodes, node_weights)` (`node_weights = weights * nodes` for $H_1$, `weights * (1.0 - nodes)` for $H_0$).
     - `avf_logdet(sys, mass, tau, pos0, pos1, nodes, weights)`: `(0.0, 1.0)` when `n_pts == 1`; $O(\text{dim})$ exact diagonal sum when diagonal; otherwise symmetric `dim × dim` `slogdet` via `jax.vmap` over `jnp.eye(dim)`.
   - **Step & trajectory builders:**
     - `leapfrog_step(sys, state, tau, mass)` (`pos`-first split drift–kick–drift for golden parity; 1 `grad_pot` call per step)
     - `avf_step(sys, state, tau, mass, solver_fn, nodes, weights, compute_logdet=False)`
     - `build_integrator(sys, config)`: validates `(config.integrator, config.solver)` pairs; returned `integrate(state, tau=None, n_steps=None, mass=None)` uses `jax.lax.fori_loop` when `config.debug=False` returning `(PhaseState, IntegInfo)` and `jax.lax.scan` when `config.debug=True` returning `(PhaseState, DebugInfo)`.

6. **`CHMC/sampler.py` (rewrite):**
   - `draw_momentum(pos, key, mass) -> mom`
   - `accept_reject(delta_h, key, logdet=0.0, valid=True) -> bool`
   - `init_chain(sys, init) -> ChainCarry`: accepts initial `pos` array or `PhaseState` and evaluates initial `pot = sys.pot(state.pos)`.
   - `build_kernel(sys, config)`:
     - Carry is `ChainCarry(state, pot)`; caches `pot` across transitions (1 `pot(pos)` evaluation per transition instead of 2).
     - Uniform energy difference: `delta_h = energy_star - energy_0`.
     - Validity guard: rejects any proposal with non-finite `(pos, mom, pot, delta_h, logdet)` and optionally unconverged steps when `config.reject_unconverged=True`.
     - Emits `(ChainCarry, SampleRecord)`.
   - `sample(sys, config, init, keys) -> SampleRecord`, plus `extract_positions`, `extract_momenta`, `extract_energy`.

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
   - Port `benchmark_ess.py` onto `chmc` (`SeparableSystem`, `config_for`, `build_kernel`, `init_chain`), deleting its custom `make_kernel` finite-guard wrapper and duplicate `probe()` loop.
   - Confirm `grep -r jaxopt CHMC/ --include='*.py'` returns empty.

---

## `v3.1` Open Hooks (Stan Competitiveness & Randomized Jacobian Roadmap)
1. **Forward-mode ODE sensitivities & KDK gradient caching:** Add `ad='forward' | 'reverse'` + `value_and_grad` to `target.complete` (recovering the $2\times$ forward-mode RK4 speedup in `docs/benchmark_report.md`) and optional kick–drift–kick `grad_pot` caching in `ChainCarry`.
2. **Native Stan windowed warmup:** Dual-averaging step-size adaptation and Welford diagonal/dense `Mass` estimation driving `integrate(state, tau=tau_step, n_steps=n_step, mass=mass_win)` inside JIT with zero recompilations.
3. **Dynamic trajectories & multi-chain execution:** Jittered-length HMC / NUTS and 4-thread multi-chain runner (`sample_chains(..., parallel='threads' | 'vmap')`).
4. **Adaptive & stiff ODEs:** `PIDController(rtol, atol)` and implicit stiff `kvaerno5` (`ode_bdf` parity) in `ode.py`.
5. **Randomized Jacobian / `logdet` approximations:** Plug Stochastic Lanczos Quadrature (SLQ) or paired Hutch++ probes directly into `avf_matvec` for $(H_0, H_1)$ to estimate $\log|\det A_0| - \log|\det A_1|$ in $O(k \cdot \text{dim})$.

---

## Verification
Ask before running JAX tests, per `CLAUDE.md`. Implement `CHMC/tests_v3.py` covering:
- **Target derivatives:** closed-form `grad`, `hvp`, and `hess_diag` match autodiff across all 6 target families; `banana` and `p_chi` samplers match moments/modes.
- **Schur matvec & `logdet` parity:** `avf_matvec` matches `jax.jacfwd(res_fn) @ vec` on `p_gauss` and `funnel`; Schur-reduced `dim × dim` (and $O(\text{dim})$ diagonal) `avf_logdet` matches full `2*dim × 2*dim` phase-space `slogdet(jax.jacfwd(step))` to machine precision, and equals `0.0` for `n_pts = 1`.
- **Anderson vs `jaxopt`:** `solver.anderson` matches the golden `jaxopt.AndersonAcceleration` fixed point on an AVF step.
- **Solver agreement:** all 5 solvers (`fpi`, `aa`, `newton_cg`, `newton_gmres`, `newton_dense`) reach the same AVF step within `tol`; Jacobi-preconditioned `newton_cg` converges in 1 linear iteration on `p_gauss`.
- **Energy conservation:** on `beta = 4` `p_gauss` with `n_pts >= 3`, `|delta_h|` is bounded by solver tolerance.
- **Leapfrog & HMC golden parity:** `leapfrog` matches `CHMC/tests/data/lf_traj.npy`, and `sample` with `'LF'` reproduces `CHMC/tests/data/hmc_samples.npy` (with unified `delta_h = energy_star - energy_0` and `pot` carry-caching active).
- **Validation & guards:** `build_integrator` raises `ValueError` on invalid `(integrator, solver)` pairs; `build_kernel` rejects non-finite proposals (and unconverged steps when `reject_unconverged=True`).
- **ODE & Model parity:** an LV `Model` built with `model.py` + `ode.py` (`rk4` and `tsit5` with `DirectAdjoint`) matches `lv_model.build_model(...)[0](phi)` and supports non-crashing `target.hvp(phi, vec)` on both equal and unequal observation times `ts`.
- **Constraints:** `unconstrain(constrain(phi)) == phi` and `log_jac(phi)` matches autodiff $\log|\det \partial\theta/\partial\phi|$ for `real`, `positive`, and `interval`.

Run with `python -m pytest CHMC/tests_v3.py -q`.
