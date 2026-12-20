"""Log density targets, derivatives, and reference samplers."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jax import Array


class Target(NamedTuple):
    """Describe a log density and its derivatives on a flat position.

    ``hess_diag`` implies a diagonal Hessian. ``sample(key, count)`` returns ``(count, dim)``.
    """

    dim: int
    logpdf: Callable[[Array], Array]
    grad: Callable[[Array], Array] | None = None
    hvp: Callable[[Array, Array], Array] | None = None
    hess_diag: Callable[[Array], Array] | None = None
    sample: Callable[[Array, int], Array] | None = None
    var_true: Array | None = None
    mode: Array | None = None


def complete(target: Target) -> Target:
    """Fill missing log density derivatives, using the supplied gradient when available."""
    grad = target.grad if target.grad is not None else jax.grad(target.logpdf)
    hvp = target.hvp
    if hvp is None:

        def hvp(pos: Array, vec: Array) -> Array:
            return jax.jvp(grad, (pos,), (vec,))[1]

    return target._replace(grad=grad, hvp=hvp)


def gaussian(
    dim: int | None = None,
    prec: Array | None = None,
    cov: Array | None = None,
    prec_mv: Callable[[Array], Array] | None = None,
) -> Target:
    """Build a centered Gaussian from a precision map or an SPD matrix.

    Vectors specify diagonals. Identity and callable precision require ``dim``.
    """
    if sum(arg is not None for arg in (prec, cov, prec_mv)) > 1:
        raise ValueError("Supply at most one of prec, cov, or prec_mv.")

    hess_diag = None
    matrix = prec if cov is None else cov
    if matrix is not None:
        matrix = jnp.asarray(matrix)
        if matrix.ndim != 1 and (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]):
            raise ValueError("Precision or covariance must be a vector or a square matrix.")
        if dim is not None and dim != matrix.shape[0]:
            raise ValueError("dim must match the precision or covariance shape.")
        dim = matrix.shape[0]
        if matrix.ndim == 1:
            diag_prec = matrix if cov is None else 1.0 / matrix

            def prec_mv(vec: Array) -> Array:
                return diag_prec * vec

            def hess_diag(pos: Array) -> Array:
                return -prec_mv(jnp.ones_like(pos))

        elif cov is not None:
            chol = jnp.linalg.cholesky(matrix)

            def prec_mv(vec: Array) -> Array:
                return jsp.linalg.cho_solve((chol, True), vec)

        else:

            def prec_mv(vec: Array) -> Array:
                return matrix @ vec

    if dim is None:
        raise ValueError("Supply dim with an identity or callable precision.")
    if prec_mv is None:

        def prec_mv(vec: Array) -> Array:
            return vec

        def hess_diag(pos: Array) -> Array:
            return -jnp.ones_like(pos)

    def logpdf(pos: Array) -> Array:
        return -0.5 * jnp.dot(pos, prec_mv(pos))

    def grad(pos: Array) -> Array:
        return -prec_mv(pos)

    def hvp(pos: Array, vec: Array) -> Array:
        return -prec_mv(vec)

    return Target(dim, logpdf, grad, hvp, hess_diag)


def tridiag_prec(dim: int, eps: float | Array) -> Array:
    """Return a precision matrix with unit diagonal and off-diagonals ``eps``."""
    dtype = jnp.result_type(eps, 1.0)
    off_diag = jnp.full(dim - 1, eps, dtype=dtype)
    return jnp.eye(dim, dtype=dtype) + jnp.diag(off_diag, 1) + jnp.diag(off_diag, -1)


def max_tau(mat: Array) -> Array:
    """Return the leapfrog stability limit for symmetric precision and unit mass."""
    return 2.0 / jnp.sqrt(jnp.linalg.eigvalsh(mat)[-1])


def p_gauss(dim: int, beta: float) -> Target:
    """Build the separable target with potential ``sum(abs(pos)**beta) / beta``.

    The Hessian is defined everywhere when ``beta >= 2``.
    """

    def logpdf(pos: Array) -> Array:
        return -jnp.sum(jnp.abs(pos) ** beta) / beta

    def grad(pos: Array) -> Array:
        return -jnp.sign(pos) * jnp.abs(pos) ** (beta - 1.0)

    def hess_diag(pos: Array) -> Array:
        return -(beta - 1.0) * jnp.abs(pos) ** (beta - 2.0)

    def hvp(pos: Array, vec: Array) -> Array:
        return hess_diag(pos) * vec

    return Target(dim, logpdf, grad, hvp, hess_diag)


def p_chi(dof: float, power: float) -> Target:
    """Build the density proportional to r**(dof-1) exp(-r**power/power) for r > 0.

    Use the boundary value as the limiting mode when ``dof <= 1``.
    """
    if dof <= 0 or power <= 0:
        raise ValueError("dof and power must be positive.")

    def logpdf(pos: Array) -> Array:
        radius = pos[0]
        in_support = radius > 0.0
        safe_radius = jnp.where(in_support, radius, 1.0)
        log_density = (dof - 1.0) * jnp.log(safe_radius) - safe_radius**power / power
        return jnp.where(in_support, log_density, -jnp.inf)

    def grad(pos: Array) -> Array:
        radius = jnp.where(pos > 0.0, pos, jnp.nan)
        return (dof - 1.0) / radius - radius ** (power - 1.0)

    def hess_diag(pos: Array) -> Array:
        radius = jnp.where(pos > 0.0, pos, jnp.nan)
        return -(dof - 1.0) / radius / radius - (power - 1.0) * radius ** (power - 2.0)

    def hvp(pos: Array, vec: Array) -> Array:
        return hess_diag(pos) * vec

    def sample(key: Array, n_samples: int) -> Array:
        log_gamma = jr.loggamma(key, dof / power, shape=(n_samples, 1))
        return jnp.exp((jnp.log(power) + log_gamma) / power)

    mode = jnp.array([max(dof - 1.0, 0.0) ** (1.0 / power)])
    return Target(1, logpdf, grad, hvp, hess_diag, sample, mode=mode)


def funnel(dim: int = 10, sigma: float = 3.0) -> Target:
    """Build Neal's funnel with y ~ N(0, sigma**2) and x | y ~ N(0, exp(y))."""
    n_inner = dim - 1
    inv_var_y = 1.0 / sigma**2

    def logpdf(pos: Array) -> Array:
        yy, xs = pos[0], pos[1:]
        return -0.5 * (inv_var_y * yy**2 + jnp.dot(xs, jnp.exp(-yy) * xs) + n_inner * yy)

    def grad(pos: Array) -> Array:
        yy, xs = pos[0], pos[1:]
        weighted_xs = jnp.exp(-yy) * xs
        grad_y = -inv_var_y * yy + 0.5 * (jnp.dot(weighted_xs, xs) - n_inner)
        return jnp.concatenate((grad_y[None], -weighted_xs))

    def hvp(pos: Array, vec: Array) -> Array:
        yy, xs = pos[0], pos[1:]
        vec_y, vec_x = vec[0], vec[1:]
        inv_var_x = jnp.exp(-yy)
        weighted_xs = inv_var_x * xs
        hess_yy = -inv_var_y - 0.5 * jnp.dot(weighted_xs, xs)
        hvp_y = hess_yy * vec_y + jnp.dot(weighted_xs, vec_x)
        hvp_x = weighted_xs * vec_y - inv_var_x * vec_x
        return jnp.concatenate((hvp_y[None], hvp_x))

    def sample(key: Array, n_samples: int) -> Array:
        std_norm = jr.normal(key, (n_samples, dim))
        ys = sigma * std_norm[:, :1]
        xs = jnp.exp(0.5 * ys) * std_norm[:, 1:]
        return jnp.concatenate((ys, xs), axis=1)

    var_true = jnp.concatenate(
        (
            jnp.array([sigma**2]),
            jnp.full(n_inner, jnp.exp(sigma**2 / 2.0)),
        )
    )
    return Target(dim, logpdf, grad, hvp, sample=sample, var_true=var_true)


def gmm(weights: Array, locs: Array, scales: Array) -> Target:
    """Build a product of 1D normal mixtures from broadcast-compatible parameter arrays.

    The last axis indexes components. Use shape ``(dim, n_components)`` for multiple coordinates.
    """
    weights, locs, scales = jnp.broadcast_arrays(weights, locs, scales)
    dim = weights.shape[0] if weights.ndim == 2 else 1
    log_weights = jnp.log(weights)
    inv_vars = 1.0 / scales**2

    def component_logpdfs(pos: Array) -> Array:
        return log_weights + jsp.stats.norm.logpdf(pos[:, None], locs, scales)

    def logpdf(pos: Array) -> Array:
        return jnp.sum(jsp.special.logsumexp(component_logpdfs(pos), axis=-1))

    def hess_diag(pos: Array) -> Array:
        responsibilities = jax.nn.softmax(component_logpdfs(pos), axis=-1)
        scores = (locs - pos[:, None]) * inv_vars
        mean_score = jnp.sum(responsibilities * scores, axis=-1, keepdims=True)
        return jnp.sum(responsibilities * ((scores - mean_score) ** 2 - inv_vars), axis=-1)

    return complete(Target(dim, logpdf, hess_diag=hess_diag))


def banana(x0: float = 3.0, y0: float = 3.0, rho: float = 0.9) -> Target:
    """Build the bent Gaussian with mode ``(x0, y0)`` and unit-Jacobian bending."""
    x_shift = x0 * rho
    y_shift = y0 - (x0 - x_shift) ** 2

    def mean_y(xx: Array) -> Array:
        return y_shift + (xx - x_shift) ** 2

    def logpdf(pos: Array) -> Array:
        xx, yy = pos
        return -((xx - x0) ** 2) - (yy - mean_y(xx)) ** 2

    def sample(key: Array, n_samples: int) -> Array:
        noise = jr.normal(key, (n_samples, 2)) / jnp.sqrt(2.0)
        xs = x0 + noise[:, 0]
        ys = mean_y(xs) + noise[:, 1]
        return jnp.stack((xs, ys), axis=1)

    return complete(Target(2, logpdf, sample=sample, mode=jnp.array([x0, y0])))
