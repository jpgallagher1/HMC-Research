"""Pure array and chain diagnostics including exact 1D and sliced Wasserstein-1."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from chmc.datatypes import SampleRecord


def accept_rate(records: SampleRecord | Array) -> Array:
    """Return the mean acceptance fraction from a SampleRecord or boolean array."""
    accepted = records.accepted if isinstance(records, SampleRecord) else records
    return jnp.mean(accepted)


def cov(samples: Array) -> Array:
    """Compute the unbiased sample covariance matrix for samples shaped (n_samples, dim)."""
    centered = samples - jnp.mean(samples, axis=0)
    count = samples.shape[0]
    return (centered.T @ centered) / (count - 1)


def cov_diag(samples: Array, sample_axis: int = 0, ddof: int = 1) -> Array:
    """Compute the diagonal of the sample covariance along sample_axis."""
    return jnp.var(samples, axis=sample_axis, ddof=ddof)


def masked_cov_diag(
    samples: Array, mask: Array, sample_axis: int = 0, ddof: int = 1
) -> Array:
    """Compute diagonal covariance over samples selected by a 1D boolean mask."""
    weights = mask.astype(samples.dtype)
    count = jnp.sum(weights)
    expand = [1] * samples.ndim
    expand[sample_axis] = mask.shape[0]
    weights = weights.reshape(expand)
    mean = jnp.sum(samples * weights, axis=sample_axis, keepdims=True) / count
    var = jnp.sum(weights * (samples - mean) ** 2, axis=sample_axis)
    return var / (count - ddof)


def max_trace_diff(mat_a: Array, mat_b: Array) -> Array:
    """Return the max absolute difference along the diagonals of mat_a and mat_b."""
    return jnp.max(jnp.abs(jnp.diag(mat_a) - jnp.diag(mat_b)))


def max_diff(mat_a: Array, mat_b: Array) -> Array:
    """Return the max absolute entrywise difference between mat_a and mat_b."""
    return jnp.max(jnp.abs(mat_a - mat_b))


def w1_1d(
    xs: Array,
    ys: Array,
    weights_x: Array | None = None,
    weights_y: Array | None = None,
) -> Array:
    """Compute exact 1D Wasserstein-1 distance between weighted empirical measures.

    Zero weights are permitted so masked prefixes keep fixed array shapes under JIT.
    """
    n_x, n_y = xs.shape[0], ys.shape[0]
    wx = jnp.full(n_x, 1.0 / n_x, dtype=xs.dtype) if weights_x is None else weights_x
    wy = jnp.full(n_y, 1.0 / n_y, dtype=ys.dtype) if weights_y is None else weights_y
    merged = jnp.concatenate((xs, ys))
    signed_weights = jnp.concatenate((wx, -wy))
    order = jnp.argsort(merged)
    merged_sorted = merged[order]
    cdf_diff = jnp.cumsum(signed_weights[order])[:-1]
    return jnp.sum(jnp.abs(cdf_diff) * jnp.diff(merged_sorted))


def build_sw1(dim: int, n_proj: int, key: Array) -> tuple[Callable, Array]:
    """Sample n_proj unit directions and return (sw1_fn, directions)."""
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
    """Evaluate pooled sliced W1 at masked prefix lengths using a single JIT compile."""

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
