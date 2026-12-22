"""
Description:
    Differentiable ODE solves for ODE-based targets: fixed-step RK4 written as a
    jax.lax.scan, and Diffrax Tsit5 with DirectAdjoint.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-12-19
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


class ODE(NamedTuple):
    """dy/dt = rhs(t, y, args), y shape (n_states,). The order (t, y, args) matches Diffrax."""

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
    """
    y(t) at the observation times ts, shape (len(ts), n_states), with y(ts[0]) = y0.
    ts must be strictly increasing; ts and dt must be concrete (not traced).
        'rk4'    classical RK4. Every gap ts[k+1] - ts[k] gets the same number of
                 equal substeps, n_sub = ceil(max gap / dt), so unequal grids compile once.
        'tsit5'  Diffrax Tsit5 with constant step dt and DirectAdjoint, which supports
                 forward-over-reverse HVPs.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if method not in ("rk4", "tsit5"):
        raise ValueError("method must be 'rk4' or 'tsit5'.")
    y0 = jnp.asarray(y0)
    if y0.shape != (ode.n_states,):
        raise ValueError(f"Expected y0 shape ({ode.n_states},), got {y0.shape}.")

    ts_np = np.asarray(ts, dtype=float)
    if ts_np.ndim != 1 or ts_np.size < 1:
        raise ValueError("ts must be a non-empty 1D array.")
    if ts_np.size == 1:
        return y0[None]
    gaps = np.diff(ts_np)
    if np.any(gaps <= 0.0):
        raise ValueError("Observation times ts must be strictly increasing.")

    ts_jnp = jnp.asarray(ts, dtype=y0.dtype)
    if method == "rk4":
        # The 1e-12 keeps an exact ratio such as 0.1 / 0.05 at 2 substeps, not 3.
        n_sub = max(1, int(np.ceil(float(np.max(gaps)) / float(dt) - 1e-12)))
        return _rk4(ode, y0, ts_jnp, args, n_sub)
    return _tsit5(ode, y0, ts_np, ts_jnp, args, dt)


def _rk4(ode: ODE, y0: Array, ts: Array, args: Any, n_sub: int) -> Array:
    """
    Classical RK4 with n_sub equal substeps hh = (t1 - t0) / n_sub in each gap:
        k1 = f(t, y)
        k2 = f(t + hh/2, y + (hh/2) k1)
        k3 = f(t + hh/2, y + (hh/2) k2)
        k4 = f(t + hh, y + hh k3)
        y  ← y + (hh/6) (k1 + 2 k2 + 2 k3 + k4)
    """

    def gap(y_start, bounds):
        t0, t1 = bounds
        hh = (t1 - t0) / n_sub
        half_hh = 0.5 * hh

        def rk4_step(carry, _):
            tt, yy = carry
            k1 = ode.rhs(tt, yy, args)
            k2 = ode.rhs(tt + half_hh, yy + half_hh * k1, args)
            k3 = ode.rhs(tt + half_hh, yy + half_hh * k2, args)
            k4 = ode.rhs(tt + hh, yy + hh * k3, args)
            return (tt + hh, yy + (hh / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)), None

        (_, y_end), _ = jax.lax.scan(rk4_step, (t0, y_start), None, length=n_sub)
        return y_end, y_end

    _, ys = jax.lax.scan(gap, y0, (ts[:-1], ts[1:]))  # y at ts[1:]
    return jnp.concatenate((y0[None], ys), axis=0)


def _tsit5(ode: ODE, y0: Array, ts_np: np.ndarray, ts: Array, args: Any, dt: float) -> Array:
    """Diffrax Tsit5 from ts[0] to ts[-1], saved at ts, with room for T/dt steps and more."""
    import diffrax  # only needed for tsit5

    est_steps = int(np.ceil(float(ts_np[-1] - ts_np[0]) / float(dt)))
    max_steps = max(64, est_steps + ts_np.size + 16)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(ode.rhs),
        diffrax.Tsit5(),
        t0=ts[0],
        t1=ts[-1],
        dt0=jnp.asarray(dt, dtype=y0.dtype),
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(ts=ts),
        adjoint=diffrax.DirectAdjoint(),
        max_steps=max_steps,
        throw=False,
    )
    return sol.ys
