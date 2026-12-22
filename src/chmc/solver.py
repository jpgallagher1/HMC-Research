"""
Description:
    Nonlinear solvers for the implicit AVF step: fixed-point iteration (FPI),
    Anderson acceleration (AA), and Newton's method with CG, GMRES or a dense solve.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

    Each solver is one jax.lax.while_loop over Iterates. The caller supplies
    at(xx), which evaluates everything the solver needs at xx, so the work done
    there (the AVF step's ḡ) comes back with the final iterate.

Author: John Gallagher
Created: 2026-12-19
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array

from chmc.datatypes import SolveInfo


class Iterate(NamedTuple):
    """
    A solver iterate xx and what the caller computed at it.
        xx:         current guess
        GG:         fixed-point map G(xx), for fpi and anderson (None for newton)
        RR:         residual R(xx), zero at the solution, for newton (None otherwise)
        resid_norm: stopping error at xx, compared with tol
        extra:      anything else computed at xx that the caller wants back
                    (the AVF step keeps ḡ here so the momentum update reuses it)
    """

    xx: Array
    GG: Array | None
    RR: Array | None
    resid_norm: Array
    extra: Any = None


def _not_done(n_iter, it: Iterate, tol, max_iter) -> Array:
    """Keep going while the error is finite and above tol and updates remain."""
    return (n_iter < max_iter) & jnp.isfinite(it.resid_norm) & (it.resid_norm > tol)


def _solve_info(n_iter, it: Iterate, tol) -> SolveInfo:
    return SolveInfo(n_iter, it.resid_norm, jnp.isfinite(it.resid_norm) & (it.resid_norm <= tol))


def fpi(
    at: Callable[[Array], Iterate], xx0: Array, tol: float, max_iter: int
) -> tuple[Iterate, SolveInfo]:
    """
    Fixed-point iteration
        x_{k+1} = G(x_k)
    Stops when the error at x_k is <= tol or not finite, or after max_iter updates.
    Returns the last iterate, so info.resid_norm is the true error at the returned xx.
    """

    def cond(carry):
        n_iter, it = carry
        return _not_done(n_iter, it, tol, max_iter)

    def body(carry):
        n_iter, it = carry
        return n_iter + 1, at(it.GG)

    n_iter, it = jax.lax.while_loop(cond, body, (jnp.int32(0), at(xx0)))
    return it, _solve_info(n_iter, it, tol)


def anderson(
    at: Callable[[Array], Iterate],
    xx0: Array,
    aa_hist: int,
    aa_beta: float,
    tol: float,
    max_iter: int,
    reg: float = 1e-10,
) -> tuple[Iterate, SolveInfo]:
    """
    Anderson acceleration of x ← G(x) over the last m = aa_hist iterates:
        f_i     = G(x_i) - x_i
        α       = argmin ‖Σ_i α_i f_i‖   subject to Σ_i α_i = 1
        x_{k+1} = Σ_i α_i ((1 - β) x_i + β G(x_i))
    α = c / Σc where (FᵀF + λI) c = 1 over the filled history slots; the ridge
    λ = max(reg, m ε max diag(FᵀF)) stays visible in float32.
    Stopping rule and return value as in fpi.
    """
    if aa_hist < 1:
        raise ValueError("aa_hist must be positive")
    empty = jnp.zeros((aa_hist, xx0.size), dtype=xx0.dtype)  # (m, dim)

    def cond(carry):
        n_iter, it, _, _ = carry
        return _not_done(n_iter, it, tol, max_iter)

    def body(carry):
        n_iter, it, mixes, ff = carry
        dtype = it.xx.dtype
        slot = n_iter % aa_hist  # overwrite the oldest entry
        mixes = mixes.at[slot].set((1.0 - aa_beta) * it.xx + aa_beta * it.GG)
        ff = ff.at[slot].set(it.GG - it.xx)
        filled = (jnp.arange(aa_hist) <= n_iter).astype(dtype)  # empty rows of ff stay zero

        gram = ff @ ff.T  # FᵀF, (m, m)
        ridge = jnp.maximum(reg, aa_hist * jnp.finfo(dtype).eps * jnp.max(jnp.diag(gram)))
        cc = jsp.linalg.solve(gram + ridge * jnp.eye(aa_hist, dtype=dtype), filled, assume_a="pos")
        alpha = cc / jnp.sum(cc)
        return n_iter + 1, at(alpha @ mixes), mixes, ff

    n_iter, it, _, _ = jax.lax.while_loop(cond, body, (jnp.int32(0), at(xx0), empty, empty))
    return it, _solve_info(n_iter, it, tol)


def newton(
    at: Callable[[Array], Iterate],
    jac_at: Callable[[Array], Callable[[Array], Array]],
    xx0: Array,
    tol: float,
    max_iter: int,
    linsolve: str = "cg",
    lin_tol: float = 1e-8,
    lin_max_iter: int = 50,
    precond_at: Callable[[Array], Callable[[Array], Array]] | None = None,
) -> tuple[Iterate, SolveInfo]:
    """
    Newton's method on R(x) = 0 with a symmetric Jacobian J:
        solve J(x_k) dx = R(x_k),    x_{k+1} = x_k - dx
    jac_at(xx) is the matvec vv ↦ J(xx) vv. The linear solve uses linsolve:
        'cg'     conjugate gradients, for J symmetric positive definite
        'gmres'  restarted GMRES, for J symmetric indefinite
        'dense'  J built column by column and solved directly (small dim)
    lin_tol and lin_max_iter bound CG iterations or GMRES restarts, and
    precond_at(xx) is an optional preconditioner vv ↦ P⁻¹ vv for both.
    Stopping rule and return value as in fpi.
    """
    if linsolve not in ("cg", "gmres", "dense"):
        raise ValueError("linsolve must be 'cg', 'gmres' or 'dense'")

    def cond(carry):
        n_iter, it = carry
        return _not_done(n_iter, it, tol, max_iter)

    def body(carry):
        n_iter, it = carry
        jac = jac_at(it.xx)
        if linsolve == "dense":
            JJ = jax.vmap(jac)(jnp.eye(it.xx.size, dtype=it.xx.dtype))  # rows J e_i = J, symmetric
            dx = jsp.linalg.solve(JJ, it.RR, assume_a="sym")
        else:
            precond = None if precond_at is None else precond_at(it.xx)
            if linsolve == "cg":
                dx, _ = jsp.sparse.linalg.cg(
                    jac, it.RR, tol=lin_tol, maxiter=lin_max_iter, M=precond
                )
            else:
                dx, _ = jsp.sparse.linalg.gmres(
                    jac,
                    it.RR,
                    tol=lin_tol,
                    maxiter=lin_max_iter,
                    M=precond,
                    solve_method="incremental",
                )
        return n_iter + 1, at(it.xx - dx)

    n_iter, it = jax.lax.while_loop(cond, body, (jnp.int32(0), at(xx0)))
    return it, _solve_info(n_iter, it, tol)
