"""Constrained parameter bijections and Stan-style model compilation to Target."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from chmc.target import Target, complete


class Constraint(NamedTuple):
    """Bijection between unconstrained phi and constrained theta with summed log Jacobian."""

    constrain: Callable[[Array], Array]
    unconstrain: Callable[[Array], Array]
    log_jac: Callable[[Array], Array]


def real() -> Constraint:
    """Identity constraint on unconstrained real space."""
    return Constraint(
        constrain=lambda phi: phi,
        unconstrain=lambda theta: theta,
        log_jac=lambda phi: jnp.zeros((), dtype=phi.dtype),
    )


def positive() -> Constraint:
    """Exponential bijection onto (0, inf)."""
    return Constraint(
        constrain=jnp.exp,
        unconstrain=jnp.log,
        log_jac=lambda phi: jnp.sum(phi),
    )


def interval(lo: float | Array, hi: float | Array) -> Constraint:
    """Scaled sigmoid bijection onto the open interval (lo, hi)."""
    lo_np = np.asarray(lo, dtype=float)
    hi_np = np.asarray(hi, dtype=float)
    if not np.all(lo_np < hi_np):
        raise ValueError("interval requires lo < hi elementwise.")

    def constrain(phi: Array) -> Array:
        lo_arr = jnp.asarray(lo, dtype=phi.dtype)
        span = jnp.asarray(hi - lo, dtype=phi.dtype)
        return lo_arr + span * jax.nn.sigmoid(phi)

    def unconstrain(theta: Array) -> Array:
        lo_arr = jnp.asarray(lo, dtype=theta.dtype)
        hi_arr = jnp.asarray(hi, dtype=theta.dtype)
        return jnp.log(theta - lo_arr) - jnp.log(hi_arr - theta)

    def log_jac(phi: Array) -> Array:
        span = jnp.broadcast_to(jnp.asarray(hi - lo, dtype=phi.dtype), phi.shape)
        return jnp.sum(jnp.log(span) + jax.nn.log_sigmoid(phi) + jax.nn.log_sigmoid(-phi))

    return Constraint(constrain=constrain, unconstrain=unconstrain, log_jac=log_jac)


DEFAULT_REAL = real()


class Param(NamedTuple):
    """Named model parameter specification with static shape and constraint."""

    name: str
    shape: tuple[int, ...] = ()
    constraint: Constraint = DEFAULT_REAL


class _ParamSlice(NamedTuple):
    name: str
    start: int
    stop: int
    shape: tuple[int, ...]
    constraint: Constraint


@dataclass(frozen=True)
class Model:
    """Constrained probabilistic model compiling down to an unconstrained Target."""

    params: Sequence[Param]
    data: Any
    log_prior: Callable[[dict[str, Array]], Array]
    log_lik: Callable[[dict[str, Array], Any], Array]
    generated: Callable[[dict[str, Array], Any], Any] | None = None
    _slices: tuple[_ParamSlice, ...] = field(init=False, repr=False)
    dim: int = field(init=False)

    def __post_init__(self) -> None:
        params = tuple(self.params)
        seen: set[str] = set()
        slices: list[_ParamSlice] = []
        offset = 0
        for param in params:
            if param.name in seen:
                raise ValueError(f"Duplicate parameter name: {param.name!r}")
            seen.add(param.name)
            shape = tuple(param.shape)
            if any(axis < 0 for axis in shape):
                raise ValueError(f"Parameter {param.name!r} has negative shape entry: {shape}")
            size = int(prod(shape))
            slices.append(_ParamSlice(param.name, offset, offset + size, shape, param.constraint))
            offset += size
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "_slices", tuple(slices))
        object.__setattr__(self, "dim", offset)

    def constrain(self, phi: Array) -> dict[str, Array]:
        """Unpack unconstrained flat vector phi into constrained parameter arrays."""
        phi_arr = jnp.asarray(phi)
        if phi_arr.shape != (self.dim,):
            raise ValueError(f"Expected phi shape ({self.dim},), got {phi_arr.shape}.")
        return {
            item.name: item.constraint.constrain(phi_arr[item.start : item.stop].reshape(item.shape))
            for item in self._slices
        }

    def unconstrain(self, theta: Mapping[str, Array]) -> Array:
        """Pack a mapping of constrained parameter arrays into flat unconstrained phi."""
        if self.dim == 0:
            return jnp.zeros((0,))
        parts = []
        for item in self._slices:
            val = jnp.asarray(theta[item.name])
            if val.shape != item.shape:
                raise ValueError(
                    f"Parameter {item.name!r} expected shape {item.shape}, got {val.shape}."
                )
            parts.append(item.constraint.unconstrain(val).reshape(-1))
        return jnp.concatenate(parts, axis=0)

    def log_jac(self, phi: Array) -> Array:
        """Sum the log absolute Jacobian determinant across all parameter constraints."""
        phi_arr = jnp.asarray(phi)
        if phi_arr.shape != (self.dim,):
            raise ValueError(f"Expected phi shape ({self.dim},), got {phi_arr.shape}.")
        total = jnp.zeros((), dtype=phi_arr.dtype)
        for item in self._slices:
            total = total + item.constraint.log_jac(
                phi_arr[item.start : item.stop].reshape(item.shape)
            )
        return total

    def generate(self, phi: Array) -> Any:
        """Evaluate generated quantities at unconstrained position phi."""
        if self.generated is None:
            raise ValueError("Model has no generated callback.")
        return self.generated(self.constrain(phi), self.data)

    def to_target(self) -> Target:
        """Compile the constrained model into an unconstrained Target with autodiff."""

        def logpdf(phi: Array) -> Array:
            theta = self.constrain(phi)
            return self.log_prior(theta) + self.log_lik(theta, self.data) + self.log_jac(phi)

        return complete(Target(self.dim, logpdf))
