"""Compatibility wrapper re-exporting pure-JAX Wasserstein helpers from chmc.metrics."""

import jax
import jax.random as jr
import numpy as np

from chmc.metrics import build_sw1 as gen_sw1
from chmc.metrics import build_sw1_prefix as gen_sw1_prefix
from chmc.metrics import w1_1d

__all__ = ["gen_sw1", "gen_sw1_prefix", "w1_1d"]


if __name__ == "__main__":
    from scipy.stats import wasserstein_distance

    jax.config.update("jax_enable_x64", True)
    keys = jr.split(jr.key(0), 4)
    xs, ys = jr.normal(keys[0], (300,)), 0.5 + 2.0 * jr.normal(keys[1], (500,))
    wx, wy = jr.uniform(keys[2], (300,)), jr.uniform(keys[3], (500,))
    wx, wy = wx / wx.sum(), wy / wy.sum()
    print(
        f"W1 1-D vs scipy: {float(w1_1d(xs, ys, wx, wy)):.12f}  "
        f"{wasserstein_distance(np.asarray(xs), np.asarray(ys), np.asarray(wx), np.asarray(wy)):.12f}"
    )

    dim = 5
    mat_x = jr.normal(keys[0], (400, dim))
    mat_y = jr.normal(keys[1], (600, dim)) + 0.3
    sw1_fn, dirs = gen_sw1(dim, 200, jr.key(7))
    try:
        import ot

        ref = ot.sliced_wasserstein_distance(
            np.asarray(mat_x), np.asarray(mat_y), p=1, projections=np.asarray(dirs.T)
        )
        print(f"SW1 vs POT:      {float(sw1_fn(mat_x, mat_y)):.12f}  {float(ref):.12f}")
    except ImportError:
        print("POT not installed, skipping POT cross-check")

    n_chains, n_steps = 3, 200
    chains = jr.normal(keys[2], (n_chains, n_steps, dim))
    lens = jax.numpy.array([10, 50, 200])
    prefixed = gen_sw1_prefix(sw1_fn)(chains, mat_y, lens)
    sliced = jax.numpy.array(
        [sw1_fn(chains[:, :length].reshape(-1, dim), mat_y) for length in (10, 50, 200)]
    )
    print(f"prefix vs slice: max |diff| = {float(jax.numpy.max(jax.numpy.abs(prefixed - sliced))):.2e}")
