"""
Description:
    MCMC diagnostics and metrics: acceptance rate, covariance errors, and exact
    1D and sliced Wasserstein-1 distances. Pure array functions.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from chmc.datatypes import SampleRecord


def accept_rate(records: SampleRecord | Array) -> Array:
    """Fraction of accepted transitions, from a SampleRecord or a boolean array."""
    accepted = records.accepted if isinstance(records, SampleRecord) else records
    return jnp.mean(accepted)


def cov(XX: Array) -> Array:
    """Sample covariance (X - X̄)ᵀ (X - X̄) / (n - 1) of samples XX, shape (n, dim)."""
    centered = XX - jnp.mean(XX, axis=0)
    return (centered.T @ centered) / (XX.shape[0] - 1)


def cov_diag(XX: Array, sample_axis: int = 0, ddof: int = 1) -> Array:
    """Diagonal of the sample covariance (the variances) along sample_axis."""
    return jnp.var(XX, axis=sample_axis, ddof=ddof)


def masked_cov_diag(XX: Array, mask: Array, sample_axis: int = 0, ddof: int = 1) -> Array:
    """
    Variances over the samples kept by a 1D boolean mask (e.g. accepted), without
    building a ragged array:
        var = Σ w (X - X̄_w)² / (Σ w - ddof),    X̄_w = Σ w X / Σ w
    """
    ww = mask.astype(XX.dtype)
    nn = jnp.sum(ww)  # number of kept samples
    shape = [1] * XX.ndim
    shape[sample_axis] = mask.shape[0]
    ww = ww.reshape(shape)  # broadcast along sample_axis
    mean = jnp.sum(XX * ww, axis=sample_axis, keepdims=True) / nn
    var = jnp.sum(ww * (XX - mean) ** 2, axis=sample_axis)
    return var / (nn - ddof)


def max_trace_diff(AA: Array, BB: Array) -> Array:
    """max_i |A_ii - B_ii|."""
    return jnp.max(jnp.abs(jnp.diag(AA) - jnp.diag(BB)))


def max_diff(AA: Array, BB: Array) -> Array:
    """max_ij |A_ij - B_ij|."""
    return jnp.max(jnp.abs(AA - BB))


def w1_1d(
    xs: Array,
    ys: Array,
    weights_x: Array | None = None,
    weights_y: Array | None = None,
) -> Array:
    """
    Exact 1D Wasserstein-1 distance between weighted empirical measures,
        W1 = ∫ |F_x(t) - F_y(t)| dt
    with uniform weights by default. Zero weights are allowed, so masked prefixes
    keep fixed shapes under jit.
    """
    n_x, n_y = xs.shape[0], ys.shape[0]
    wx = jnp.full(n_x, 1.0 / n_x, dtype=xs.dtype) if weights_x is None else weights_x
    wy = jnp.full(n_y, 1.0 / n_y, dtype=ys.dtype) if weights_y is None else weights_y
    merged = jnp.concatenate((xs, ys))
    signed_weights = jnp.concatenate((wx, -wy))
    order = jnp.argsort(merged)
    merged_sorted = merged[order]
    cdf_diff = jnp.cumsum(signed_weights[order])[:-1]  # F_x - F_y between sorted points
    return jnp.sum(jnp.abs(cdf_diff) * jnp.diff(merged_sorted))


def build_sw1(dim: int, n_proj: int, key: Array) -> tuple[Callable, Array]:
    """
    Sliced W1: the mean of w1_1d over n_proj random unit directions θ_k,
        SW1(x, y) = (1/n_proj) Σ_k W1(x θ_k, y θ_k)
    Returns (sw1_fn, directions); the directions are fixed when built.
    """
    raw = jr.normal(key, (n_proj, dim))
    dirs = raw / jnp.linalg.norm(raw, axis=1, keepdims=True)
    vec_w1 = jax.vmap(w1_1d, in_axes=(1, 1, None, None))

    def sw1_fn(
        xs: Array,
        ys: Array,
        weights_x: Array | None = None,
        weights_y: Array | None = None,
    ) -> Array:
        proj_x = xs @ dirs.T
        proj_y = ys @ dirs.T
        return jnp.mean(vec_w1(proj_x, proj_y, weights_x, weights_y))

    return sw1_fn, dirs


def build_sw1_prefix(sw1_fn: Callable) -> Callable:
    """
    Pooled sliced W1 of the first n samples of every chain, for each n in lengths:
        sw1_prefix(chains, ref, lengths),   chains shape (n_chains, n_steps, dim)
    Prefixes are masks with zero weights, so one jit compile covers all lengths.
    """

    def sw1_prefix(chains: Array, ref: Array, lengths: Array) -> Array:
        n_chains, n_steps, dim = chains.shape
        flat_chains = chains.reshape(n_chains * n_steps, dim)
        indices = jnp.arange(n_steps)

        def at_length(prefix_len: Array) -> Array:
            mask = (indices < prefix_len).astype(chains.dtype)
            weights = jnp.tile(mask, n_chains) / (n_chains * prefix_len)
            return sw1_fn(flat_chains, ref, weights_x=weights)

        return jax.lax.map(at_length, lengths)

    return sw1_prefix
