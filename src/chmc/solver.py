"""Fixed-point and Newton solvers for flat vectors with terminal residual checks."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array

from chmc.datatypes import IntegratorConfig, SolveInfo


VectorFn = Callable[[Array], Array]
OperatorAt = Callable[[Array], VectorFn]
Evaluator = Callable[[Array], tuple[Array, Array, Array]]


def _iterate(evaluate, update, x0, tol, max_iter, history=()):
    """Evaluate once at x0 and once per update, retaining the final auxiliary value."""

    def needs_update(carry):
        count, _, (_, norm, _), _ = carry
        return (count < max_iter) & jnp.isfinite(norm) & (norm > tol)

    def advance(carry):
        count, xt, (value, _, _), history = carry
        xn, history = update(xt, value, count, history)
        return count + 1, xn, evaluate(xn), history

    initial = (jnp.int32(0), x0, evaluate(x0), history)
    count, sol, (_, norm, aux), _ = jax.lax.while_loop(needs_update, advance, initial)
    return sol, SolveInfo(count, norm, jnp.isfinite(norm) & (norm <= tol)), aux


def _picard(xt, mapped, count, history):
    """Use the latest map value as the next iterate."""
    return mapped, history


def _anderson(evaluate, x0, aa_hist, aa_beta, tol, max_iter, reg=1e-10):
    """Minimize the regularized residual over affine combinations of recent iterates."""
    if aa_hist < 1:
        raise ValueError("aa_hist must be positive")
    zeros = jnp.zeros((aa_hist, x0.size), dtype=x0.dtype)

    def update(xt, mapped, count, history):
        candidates, residuals = history
        slot = count % aa_hist
        candidates = candidates.at[slot].set((1.0 - aa_beta) * xt + aa_beta * mapped)
        residuals = residuals.at[slot].set(mapped - xt)
        active = (jnp.arange(aa_hist) <= count).astype(xt.dtype)

        # Unfilled rows stay zero. Keep the ridge visible even in float32.
        gram = residuals @ residuals.T
        floor = aa_hist * jnp.finfo(xt.dtype).eps * jnp.max(jnp.diag(gram))
        ridge = jnp.maximum(reg, floor)
        system = gram + ridge * jnp.eye(aa_hist, dtype=xt.dtype)
        coeff = jsp.linalg.solve(system, active, assume_a="pos")
        weights = coeff / jnp.sum(coeff)
        return weights @ candidates, (candidates, residuals)

    return _iterate(evaluate, update, x0, tol, max_iter, (zeros, zeros))


def _newton(
    evaluate,
    matvec_at,
    x0,
    tol,
    max_iter,
    linsolve,
    lin_tol=None,
    lin_max_iter=None,
    precond_at=None,
):
    """Solve the current linearization for a correction at each nonlinear update."""

    def update(xt, res, count, history):
        matvec = matvec_at(xt)
        if linsolve == "dense":
            jac = jax.vmap(matvec)(jnp.eye(xt.size, dtype=xt.dtype))
            dx = jsp.linalg.solve(jac, res, assume_a="sym")
        else:
            precond = None if precond_at is None else precond_at(xt)
            if linsolve == "cg":
                dx, _ = jsp.sparse.linalg.cg(
                    matvec, res, tol=lin_tol, maxiter=lin_max_iter, M=precond
                )
            else:
                dx, _ = jsp.sparse.linalg.gmres(
                    matvec,
                    res,
                    tol=lin_tol,
                    maxiter=lin_max_iter,
                    M=precond,
                    solve_method="incremental",
                )
        return xt - dx, history

    return _iterate(evaluate, update, x0, tol, max_iter)


def _map_evaluator(fp_fn):
    def evaluate(xt):
        mapped = fp_fn(xt)
        return mapped, jnp.linalg.norm(mapped - xt), None

    return evaluate


def _residual_evaluator(res_fn):
    def evaluate(xt):
        res = res_fn(xt)
        return res, jnp.linalg.norm(res), None

    return evaluate


def fpi(fp_fn: VectorFn, x0: Array, tol: float, max_iter: int) -> tuple[Array, SolveInfo]:
    """Iterate a fixed-point map until the Euclidean norm of fp_fn(xt) - xt meets tol."""
    return _iterate(_map_evaluator(fp_fn), _picard, x0, tol, max_iter)[:2]


def anderson(
    fp_fn: VectorFn,
    x0: Array,
    aa_hist: int,
    aa_beta: float,
    tol: float,
    max_iter: int,
    reg: float = 1e-10,
) -> tuple[Array, SolveInfo]:
    """Apply damped Anderson mixing with a static history of aa_hist residuals."""
    return _anderson(_map_evaluator(fp_fn), x0, aa_hist, aa_beta, tol, max_iter, reg)[:2]


def newton_krylov(
    res_fn: VectorFn,
    matvec_at: OperatorAt,
    x0: Array,
    tol: float,
    max_iter: int,
    linsolve: str = "cg",
    lin_tol: float = 1e-8,
    lin_max_iter: int = 50,
    precond_at: OperatorAt | None = None,
) -> tuple[Array, SolveInfo]:
    """Use CG for SPD Jacobians or GMRES for indefinite ones, stopping on ||res_fn||.

    lin_max_iter bounds CG iterations or GMRES restart cycles.
    """
    if linsolve not in ("cg", "gmres"):
        raise ValueError("linsolve must be 'cg' or 'gmres'")
    return _newton(
        _residual_evaluator(res_fn),
        matvec_at,
        x0,
        tol,
        max_iter,
        linsolve,
        lin_tol,
        lin_max_iter,
        precond_at,
    )[:2]


def newton_dense(
    res_fn: VectorFn, matvec_at: OperatorAt, x0: Array, tol: float, max_iter: int
) -> tuple[Array, SolveInfo]:
    """Apply Newton updates with the symmetric Jacobian assembled from basis products."""
    return _newton(_residual_evaluator(res_fn), matvec_at, x0, tol, max_iter, "dense")[:2]


@dataclass(frozen=True)
class _AvfSolver:
    """Static AVF dispatch with a shared evaluator and final gradient contract."""

    config: IntegratorConfig

    @property
    def uses_fixed_point(self) -> bool:
        """Whether the evaluator should return a map value instead of a Newton residual."""
        return self.config.solver in ("fpi", "aa")

    def __call__(
        self,
        evaluate: Evaluator,
        matvec_at: OperatorAt,
        x0: Array,
        precond_at: OperatorAt | None = None,
    ) -> tuple[Array, SolveInfo, Array]:
        """Return the final position, solve diagnostics and averaged gradient."""
        config = self.config
        method = config.solver
        if method == "fpi":
            return _iterate(evaluate, _picard, x0, config.tol, config.max_iter)
        if method == "aa":
            return _anderson(
                evaluate, x0, config.aa_hist, config.aa_beta, config.tol, config.max_iter
            )
        return _newton(
            evaluate,
            matvec_at,
            x0,
            config.tol,
            config.max_iter,
            method.removeprefix("newton_"),
            config.lin_tol,
            config.lin_max_iter,
            precond_at,
        )


def get_solver(config: IntegratorConfig) -> _AvfSolver:
    """Bind an AVF solver whose evaluator supplies (map or residual, norm, gbar)."""
    if config.solver not in ("fpi", "aa", "newton_cg", "newton_gmres", "newton_dense"):
        raise ValueError(f"Unknown AVF solver {config.solver!r}")
    return _AvfSolver(config)
