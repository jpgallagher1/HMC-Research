"""Capture the position fixed point independently of the v3 integrator."""

from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import AndersonAcceleration

jax.config.update("jax_enable_x64", True)
pos0 = jnp.array([0.7, -0.4, 1.2])
mom0 = jnp.array([0.3, 0.6, -0.1])
tau = 0.25
predictor = pos0 + tau * mom0


def fixed_point(pos1):
    """For a quartic, the exact segment-average force is a cubic polynomial."""
    force = (pos0 + pos1) * (pos0**2 + pos1**2) / 4.0
    return predictor - 0.5 * tau**2 * force


method = AndersonAcceleration(
    fixed_point, history_size=3, beta=1.0, ridge=1e-10, maxiter=100, tol=1e-14
)
result = method.run(predictor)
residual = jnp.linalg.norm(fixed_point(result.params) - result.params)
print(result.params, result.state.iter_num, residual)
assert residual < 1e-14
path = Path("CHMC/tests/data/anderson_avf.npy")
with path.open("xb") as stream:
    np.save(stream, np.asarray(result.params))
