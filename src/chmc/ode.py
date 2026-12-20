"""Differentiable ODE solvers (static-substep RK4 and DirectAdjoint Diffrax Tsit5)."""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


class ODE(NamedTuple):
    """Autonomous or non-autonomous system with rhs(ti, yi, args) matching Diffrax order."""

    rhs: Callable[[Array, Array, Any], Array]
    n_states: int


def solve(
    ode: ODE,
    y0: Array,
    ts: Array,
    args: Any = None,
    method: str = "rk4",
    dt: float = 0.01,
) -> Array:
    """Integrate ode from y0 across strictly increasing observation times ts.

    Returns state array of shape (len(ts), n_states). ``ts`` and ``dt`` must be concrete.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if method not in ("rk4", "tsit5"):
        raise ValueError("method must be 'rk4' or 'tsit5'.")

    y0_arr = jnp.asarray(y0)
    if y0_arr.shape != (ode.n_states,):
        raise ValueError(f"Expected y0 shape ({ode.n_states},), got {y0_arr.shape}.")

    ts_np = np.asarray(ts, dtype=float)
    if ts_np.ndim != 1 or ts_np.size < 1:
        raise ValueError("ts must be a non-empty 1D array.")
    if ts_np.size == 1:
        return y0_arr[None]
    gaps = np.diff(ts_np)
    if np.any(gaps <= 0.0):
        raise ValueError("Observation times ts must be strictly increasing.")

    ts_arr = jnp.asarray(ts, dtype=y0_arr.dtype)
    if method == "rk4":
        n_sub = max(1, int(np.ceil(float(np.max(gaps)) / float(dt) - 1e-12)))

        def advance_interval(yi: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            t0, t1 = bounds
            dt_sub = (t1 - t0) / n_sub
            half_dt = 0.5 * dt_sub

            def rk4_step(state: tuple[Array, Array], _) -> tuple[tuple[Array, Array], None]:
                ti, cur = state
                s1 = ode.rhs(ti, cur, args)
                s2 = ode.rhs(ti + half_dt, cur + half_dt * s1, args)
                s3 = ode.rhs(ti + half_dt, cur + half_dt * s2, args)
                s4 = ode.rhs(ti + dt_sub, cur + dt_sub * s3, args)
                nxt = cur + (dt_sub / 6.0) * (s1 + 2.0 * s2 + 2.0 * s3 + s4)
                return (ti + dt_sub, nxt), None

            (_, y_end), _ = jax.lax.scan(rk4_step, (t0, yi), None, length=n_sub)
            return y_end, y_end

        _, ys_rest = jax.lax.scan(advance_interval, y0_arr, (ts_arr[:-1], ts_arr[1:]))
        return jnp.concatenate((y0_arr[None], ys_rest), axis=0)

    import diffrax

    est_steps = int(np.ceil(float(ts_np[-1] - ts_np[0]) / float(dt)))
    max_steps = max(64, est_steps + ts_np.size + 16)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(ode.rhs),
        diffrax.Tsit5(),
        t0=ts_arr[0],
        t1=ts_arr[-1],
        dt0=jnp.asarray(dt, dtype=y0_arr.dtype),
        y0=y0_arr,
        args=args,
        saveat=diffrax.SaveAt(ts=ts_arr),
        adjoint=diffrax.DirectAdjoint(),
        max_steps=max_steps,
        throw=False,
    )
    return sol.ys
