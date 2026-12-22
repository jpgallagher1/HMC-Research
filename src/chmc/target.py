"""
Description:
    Target densities π(q): log densities, their derivatives, and exact samplers.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jax import Array


class Target(NamedTuple):
    """
    Target density π on flat positions qq, shape (dim,).
        logpdf(qq)          log π(qq), up to a constant
        grad(qq)            ∇ log π(qq)
        hvp(qq, vv)         ∇² log π(qq) vv
        diag_hess(qq)       diag ∇² log π(qq); give it only when ∇² log π is diagonal
        sample(key, n)      n exact draws, shape (n, dim)
        var_true, mode      known variances and mode, when there are any
    grad and hvp may be None: fill_derivatives fills them in with autodiff.
    """

    dim: int
    logpdf: Callable[[Array], Array]
    grad: Callable[[Array], Array] | None = None
    hvp: Callable[[Array, Array], Array] | None = None
    diag_hess: Callable[[Array], Array] | None = None
    sample: Callable[[Array, int], Array] | None = None
    var_true: Array | None = None
    mode: Array | None = None


def fill_derivatives(target: Target) -> Target:
    """
    Fill in a missing ∇ log π with jax.grad, and a missing ∇² log π vv with a jvp of
    the gradient (forward over reverse; uses a supplied grad when there is one).
    """
    grad = target.grad if target.grad is not None else jax.grad(target.logpdf)
    hvp = target.hvp
    if hvp is None:

        def hvp(qq: Array, vv: Array) -> Array:
            return jax.jvp(grad, (qq,), (vv,))[1]

    return target._replace(grad=grad, hvp=hvp)


def gaussian(
    dim: int | None = None,
    prec: Array | None = None,
    cov: Array | None = None,
    prec_dot: Callable[[Array], Array] | None = None,
) -> Target:
    """
    Centered Gaussian
        log π(q) = -½ qᵀ Λ q
    with the precision Λ given by at most one of
        prec       Λ as a matrix, or its diagonal as a vector
        cov        Λ⁻¹ as a matrix, or its diagonal as a vector
        prec_dot   the map vv ↦ Λ vv (needs dim)
        (none)     Λ = I (needs dim)
    diag_hess is set when Λ is diagonal.
    """
    if sum(arg is not None for arg in (prec, cov, prec_dot)) > 1:
        raise ValueError("Give at most one of prec, cov or prec_dot.")
    diag_hess = None

    if prec is None and cov is None:
        if dim is None:
            raise ValueError("Give dim with prec_dot or with the identity precision.")
        if prec_dot is None:

            def prec_dot(vv: Array) -> Array:
                return vv

            def diag_hess(qq: Array) -> Array:
                return -jnp.ones_like(qq)

    else:
        mat = jnp.asarray(prec if cov is None else cov)
        if mat.ndim != 1 and (mat.ndim != 2 or mat.shape[0] != mat.shape[1]):
            raise ValueError("prec or cov must be a vector or a square matrix.")
        if dim is not None and dim != mat.shape[0]:
            raise ValueError("dim must match the shape of prec or cov.")
        dim = mat.shape[0]

        if mat.ndim == 1:
            # Diagonal Λ
            lam = mat if cov is None else 1.0 / mat

            def prec_dot(vv: Array) -> Array:
                return lam * vv

            def diag_hess(qq: Array) -> Array:
                return -prec_dot(jnp.ones_like(qq))

        elif cov is not None:
            # Λ vv = Σ⁻¹ vv through the Cholesky factor of Σ
            chol = jnp.linalg.cholesky(mat)

            def prec_dot(vv: Array) -> Array:
                return jsp.linalg.cho_solve((chol, True), vv)

        else:

            def prec_dot(vv: Array) -> Array:
                return mat @ vv

    def logpdf(qq: Array) -> Array:
        return -0.5 * jnp.dot(qq, prec_dot(qq))

    def grad(qq: Array) -> Array:
        return -prec_dot(qq)

    def hvp(qq: Array, vv: Array) -> Array:
        return -prec_dot(vv)

    return Target(dim, logpdf, grad, hvp, diag_hess)


def tridiag_prec(dim: int, eps: float | Array) -> Array:
    """Tridiagonal precision: 1 on the diagonal, eps on the first off-diagonals."""
    dtype = jnp.result_type(eps, 1.0)
    off = jnp.full(dim - 1, eps, dtype=dtype)
    return jnp.eye(dim, dtype=dtype) + jnp.diag(off, 1) + jnp.diag(off, -1)


def max_tau(prec: Array) -> Array:
    """Leapfrog stability limit τ < 2/√λ_max(Λ) for a Gaussian with precision Λ and M = I."""
    return 2.0 / jnp.sqrt(jnp.linalg.eigvalsh(prec)[-1])


def p_gauss(dim: int, beta: float) -> Target:
    """
    Generalized (p-)Gaussian, separable across coordinates:
        log π(q) = -Σ |q_i|^β / β
    ∇² log π is diagonal; it is finite everywhere when β >= 2.
    """

    def logpdf(qq: Array) -> Array:
        return -jnp.sum(jnp.abs(qq) ** beta) / beta

    def grad(qq: Array) -> Array:
        return -jnp.sign(qq) * jnp.abs(qq) ** (beta - 1.0)

    def diag_hess(qq: Array) -> Array:
        return -(beta - 1.0) * jnp.abs(qq) ** (beta - 2.0)

    def hvp(qq: Array, vv: Array) -> Array:
        return diag_hess(qq) * vv

    return Target(dim, logpdf, grad, hvp, diag_hess)


def p_chi(dof: float, power: float) -> Target:
    """
    p-chi radius r > 0, a single coordinate qq = [r]:
        log π(r) = (dof - 1) log r - r^power / power,    π(r) = 0 for r <= 0
    Exact draws use r^power / power ~ Gamma(dof / power).
    The mode is (dof - 1)^(1/power), or the boundary r = 0 when dof <= 1.
    """
    if dof <= 0 or power <= 0:
        raise ValueError("dof and power must be positive.")

    def logpdf(qq: Array) -> Array:
        rr = qq[0]
        inside = rr > 0.0
        rr_safe = jnp.where(inside, rr, 1.0)  # keeps log finite so the gradient is not NaN
        log_density = (dof - 1.0) * jnp.log(rr_safe) - rr_safe**power / power
        return jnp.where(inside, log_density, -jnp.inf)

    def grad(qq: Array) -> Array:
        rr = jnp.where(qq > 0.0, qq, jnp.nan)
        return (dof - 1.0) / rr - rr ** (power - 1.0)

    def diag_hess(qq: Array) -> Array:
        rr = jnp.where(qq > 0.0, qq, jnp.nan)
        return -(dof - 1.0) / rr / rr - (power - 1.0) * rr ** (power - 2.0)

    def hvp(qq: Array, vv: Array) -> Array:
        return diag_hess(qq) * vv

    def sample(key: Array, n_samples: int) -> Array:
        log_gamma = jr.loggamma(key, dof / power, shape=(n_samples, 1))
        return jnp.exp((jnp.log(power) + log_gamma) / power)

    mode = jnp.array([max(dof - 1.0, 0.0) ** (1.0 / power)])
    return Target(1, logpdf, grad, hvp, diag_hess, sample, mode=mode)


def funnel(dim: int = 10, sigma: float = 3.0) -> Target:
    """
    Neal's funnel, qq = [y, x_1, ..., x_{dim-1}]:
        y ~ N(0, σ²),    x_i | y ~ N(0, e^y)
        log π(q) = -½ (y²/σ² + e^{-y} Σ x_i² + (dim - 1) y)
    Var[y] = σ² and Var[x_i] = e^{σ²/2}.
    """
    n_x = dim - 1
    inv_sigma2 = 1.0 / sigma**2

    def logpdf(qq: Array) -> Array:
        yy, xx = qq[0], qq[1:]
        return -0.5 * (inv_sigma2 * yy**2 + jnp.dot(xx, jnp.exp(-yy) * xx) + n_x * yy)

    def grad(qq: Array) -> Array:
        yy, xx = qq[0], qq[1:]
        ex = jnp.exp(-yy) * xx  # e^{-y} x
        grad_y = -inv_sigma2 * yy + 0.5 * (jnp.dot(ex, xx) - n_x)
        return jnp.concatenate((grad_y[None], -ex))

    def hvp(qq: Array, vv: Array) -> Array:
        yy, xx = qq[0], qq[1:]
        vv_y, vv_x = vv[0], vv[1:]
        e_y = jnp.exp(-yy)
        ex = e_y * xx  # e^{-y} x
        hess_yy = -inv_sigma2 - 0.5 * jnp.dot(ex, xx)
        hvp_y = hess_yy * vv_y + jnp.dot(ex, vv_x)
        hvp_x = ex * vv_y - e_y * vv_x
        return jnp.concatenate((hvp_y[None], hvp_x))

    def sample(key: Array, n_samples: int) -> Array:
        zz = jr.normal(key, (n_samples, dim))
        ys = sigma * zz[:, :1]
        xs = jnp.exp(0.5 * ys) * zz[:, 1:]
        return jnp.concatenate((ys, xs), axis=1)

    var_true = jnp.concatenate(
        (jnp.array([sigma**2]), jnp.full(n_x, jnp.exp(sigma**2 / 2.0)))
    )
    return Target(dim, logpdf, grad, hvp, sample=sample, var_true=var_true)


def gmm(weights: Array, locs: Array, scales: Array) -> Target:
    """
    Product of 1D Gaussian mixtures, one per coordinate:
        π(q) = Π_i Σ_k w_ik N(q_i; μ_ik, s_ik²)
    weights, locs and scales broadcast to shape (dim, n_components), or (n_components,)
    for dim = 1. ∇² log π is diagonal; with responsibilities r_ik and
    scores c_ik = (μ_ik - q_i) / s_ik²,
        ∂² log π / ∂q_i² = Σ_k r_ik ((c_ik - Σ_j r_ij c_ij)² - 1/s_ik²)
    """
    weights, locs, scales = jnp.broadcast_arrays(weights, locs, scales)
    dim = weights.shape[0] if weights.ndim == 2 else 1
    log_weights = jnp.log(weights)
    inv_vars = 1.0 / scales**2

    def log_components(qq: Array) -> Array:
        """log(w_ik N(q_i; μ_ik, s_ik²)), shape (dim, n_components)."""
        return log_weights + jsp.stats.norm.logpdf(qq[:, None], locs, scales)

    def logpdf(qq: Array) -> Array:
        return jnp.sum(jsp.special.logsumexp(log_components(qq), axis=-1))

    def diag_hess(qq: Array) -> Array:
        resp = jax.nn.softmax(log_components(qq), axis=-1)  # responsibilities r_ik
        scores = (locs - qq[:, None]) * inv_vars
        mean_score = jnp.sum(resp * scores, axis=-1, keepdims=True)
        return jnp.sum(resp * ((scores - mean_score) ** 2 - inv_vars), axis=-1)

    return fill_derivatives(Target(dim, logpdf, diag_hess=diag_hess))


def banana(x0: float = 3.0, y0: float = 3.0, rho: float = 0.9) -> Target:
    """
    Banana: a Gaussian bent along a parabola, qq = [x, y]:
        log π(x, y) = -(x - x0)² - (y - mean_y(x))²
        mean_y(x)   = y_shift + (x - x_shift)²,   x_shift = ρ x0,   y_shift = y0 - (x0 - x_shift)²
    so the mode is (x0, y0). The bend (x, y) ↦ (x, y - mean_y(x)) has unit Jacobian,
    so exact draws are x ~ N(x0, ½) and y = mean_y(x) + N(0, ½).
    """
    x_shift = x0 * rho
    y_shift = y0 - (x0 - x_shift) ** 2

    def mean_y(xx: Array) -> Array:
        return y_shift + (xx - x_shift) ** 2

    def logpdf(qq: Array) -> Array:
        xx, yy = qq
        return -((xx - x0) ** 2) - (yy - mean_y(xx)) ** 2

    def sample(key: Array, n_samples: int) -> Array:
        noise = jr.normal(key, (n_samples, 2)) / jnp.sqrt(2.0)
        xs = x0 + noise[:, 0]
        ys = mean_y(xs) + noise[:, 1]
        return jnp.stack((xs, ys), axis=1)

    return fill_derivatives(Target(2, logpdf, sample=sample, mode=jnp.array([x0, y0])))
