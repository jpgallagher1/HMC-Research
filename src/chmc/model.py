"""
Description:
    Stan-style models: constrained parameters θ, sampled through an unconstrained
    flat vector φ, compiled down to a Target.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-12-19
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable, Mapping, Sequence
from math import prod
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from chmc.target import Target, fill_derivatives


class Constraint(NamedTuple):
    """
    Elementwise bijection between unconstrained φ and constrained θ:
        constrain(φ) = θ,    unconstrain(θ) = φ,    log_jac(φ) = Σ log|∂θ/∂φ|
    """

    constrain: Callable[[Array], Array]
    unconstrain: Callable[[Array], Array]
    log_jac: Callable[[Array], Array]


def real() -> Constraint:
    """θ = φ on the real line."""
    return Constraint(
        constrain=lambda phi: phi,
        unconstrain=lambda theta: theta,
        log_jac=lambda phi: jnp.zeros((), dtype=phi.dtype),
    )


def positive() -> Constraint:
    """θ = e^φ on (0, ∞), so log|∂θ/∂φ| = φ."""
    return Constraint(
        constrain=jnp.exp,
        unconstrain=jnp.log,
        log_jac=lambda phi: jnp.sum(phi),
    )


def interval(lo: float | Array, hi: float | Array) -> Constraint:
    """
    θ = lo + (hi - lo) sigmoid(φ) on (lo, hi), so
        log|∂θ/∂φ| = log(hi - lo) + log sigmoid(φ) + log sigmoid(-φ)
    """
    if not np.all(np.asarray(lo, dtype=float) < np.asarray(hi, dtype=float)):
        raise ValueError("interval needs lo < hi elementwise.")

    def constrain(phi: Array) -> Array:
        lo_ = jnp.asarray(lo, dtype=phi.dtype)
        span = jnp.asarray(hi - lo, dtype=phi.dtype)
        return lo_ + span * jax.nn.sigmoid(phi)

    def unconstrain(theta: Array) -> Array:
        lo_ = jnp.asarray(lo, dtype=theta.dtype)
        hi_ = jnp.asarray(hi, dtype=theta.dtype)
        return jnp.log(theta - lo_) - jnp.log(hi_ - theta)

    def log_jac(phi: Array) -> Array:
        span = jnp.broadcast_to(jnp.asarray(hi - lo, dtype=phi.dtype), phi.shape)
        return jnp.sum(jnp.log(span) + jax.nn.log_sigmoid(phi) + jax.nn.log_sigmoid(-phi))

    return Constraint(constrain=constrain, unconstrain=unconstrain, log_jac=log_jac)


class Param(NamedTuple):
    """One named parameter block θ[name] with a static shape and a constraint."""

    name: str
    shape: tuple[int, ...] = ()
    constraint: Constraint = real()


class _Slot(NamedTuple):
    """Where one parameter sits in φ: phi[start:stop], reshaped to shape."""

    name: str
    start: int
    stop: int
    shape: tuple[int, ...]
    constraint: Constraint


class Model:
    """
    Model on constrained parameters θ (a dict name -> array), sampled in φ:
        log π(φ) = log p(θ) + log p(data | θ) + log|det ∂θ/∂φ|,    θ = constrain(φ)
    φ is one flat vector holding every Param in order.
        log_prior(θ), log_lik(θ, data), and optional generated(θ, data)
    """

    def __init__(
        self,
        params: Sequence[Param],
        data: Any,
        log_prior: Callable[[dict[str, Array]], Array],
        log_lik: Callable[[dict[str, Array], Any], Array],
        generated: Callable[[dict[str, Array], Any], Any] | None = None,
    ):
        self.params = tuple(params)
        self.data = data
        self.log_prior = log_prior
        self.log_lik = log_lik
        self.generated = generated

        # Lay the parameters out one after another in φ.
        slots = []
        start = 0
        for param in self.params:
            if any(slot.name == param.name for slot in slots):
                raise ValueError(f"Duplicate parameter name: {param.name!r}")
            shape = tuple(param.shape)
            if any(axis < 0 for axis in shape):
                raise ValueError(f"Parameter {param.name!r} has a negative shape entry: {shape}")
            stop = start + int(prod(shape))
            slots.append(_Slot(param.name, start, stop, shape, param.constraint))
            start = stop
        self.slots = tuple(slots)
        self.dim = start

    def _check(self, phi: Array) -> Array:
        phi = jnp.asarray(phi)
        if phi.shape != (self.dim,):
            raise ValueError(f"Expected phi shape ({self.dim},), got {phi.shape}.")
        return phi

    def constrain(self, phi: Array) -> dict[str, Array]:
        """θ = constrain(φ), as a dict name -> array."""
        phi = self._check(phi)
        return {
            slot.name: slot.constraint.constrain(phi[slot.start : slot.stop].reshape(slot.shape))
            for slot in self.slots
        }

    def unconstrain(self, theta: Mapping[str, Array]) -> Array:
        """φ = unconstrain(θ), packed into one flat vector."""
        if self.dim == 0:
            return jnp.zeros((0,))
        parts = []
        for slot in self.slots:
            value = jnp.asarray(theta[slot.name])
            if value.shape != slot.shape:
                raise ValueError(
                    f"Parameter {slot.name!r} expected shape {slot.shape}, got {value.shape}."
                )
            parts.append(slot.constraint.unconstrain(value).reshape(-1))
        return jnp.concatenate(parts, axis=0)

    def log_jac(self, phi: Array) -> Array:
        """log|det ∂θ/∂φ|, summed over every parameter."""
        phi = self._check(phi)
        total = jnp.zeros((), dtype=phi.dtype)
        for slot in self.slots:
            total = total + slot.constraint.log_jac(
                phi[slot.start : slot.stop].reshape(slot.shape)
            )
        return total

    def generate(self, phi: Array) -> Any:
        """Generated quantities generated(θ, data) at θ = constrain(φ)."""
        if self.generated is None:
            raise ValueError("Model has no generated callback.")
        return self.generated(self.constrain(phi), self.data)

    def to_target(self) -> Target:
        """Target on φ with log π(φ) as above; derivatives by autodiff."""

        def logpdf(phi: Array) -> Array:
            theta = self.constrain(phi)
            return self.log_prior(theta) + self.log_lik(theta, self.data) + self.log_jac(phi)

        return fill_derivatives(Target(self.dim, logpdf))
