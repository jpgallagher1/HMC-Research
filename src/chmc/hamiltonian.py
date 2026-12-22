"""
Description:
    Separable Hamiltonian H(q, p) = U(q) + K(p) and the mass matrices M in K.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array

from chmc.datatypes import QP
from chmc.target import Target, fill_derivatives

# Mass matrices act on vectors instead of storing M:
#     dot(vv)      = M vv
#     inv_dot(vv)  = M⁻¹ vv
#     sqrt_dot(zz) = L zz with L Lᵀ = M, so L zz ~ N(0, M) when zz ~ N(0, I)
#     diag_M       = diagonal of M, or None when M is dense
# Each is a pytree, so M can change inside jit without recompiling.


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class IdentityMass:
    """M = I, with nothing stored."""

    @property
    def diag_M(self) -> float:
        return 1.0

    def dot(self, vv: Array) -> Array:
        return vv

    def inv_dot(self, vv: Array) -> Array:
        return vv

    def sqrt_dot(self, zz: Array) -> Array:
        return zz


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DiagMass:
    """M = diag(diag), with positive entries."""

    diag: Array

    @property
    def diag_M(self) -> Array:
        return self.diag

    def dot(self, vv: Array) -> Array:
        return self.diag * vv

    def inv_dot(self, vv: Array) -> Array:
        return vv / self.diag

    def sqrt_dot(self, zz: Array) -> Array:
        return jnp.sqrt(self.diag) * zz


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DenseMass:
    """M = L Lᵀ, stored as its lower Cholesky factor L = chol."""

    chol: Array

    @property
    def diag_M(self) -> None:
        return None

    def dot(self, vv: Array) -> Array:
        return self.chol @ (self.chol.T @ vv)

    def inv_dot(self, vv: Array) -> Array:
        return jsp.linalg.cho_solve((self.chol, True), vv)

    def sqrt_dot(self, zz: Array) -> Array:
        return self.chol @ zz


Mass = IdentityMass | DiagMass | DenseMass


def identity_mass() -> IdentityMass:
    """M = I."""
    return IdentityMass()


def diag_mass(diag: Array) -> DiagMass:
    """M = diag(diag)."""
    return DiagMass(jnp.asarray(diag))


def dense_mass(MM: Array) -> DenseMass:
    """M from a symmetric positive definite matrix MM, factored once here."""
    return DenseMass(jnp.linalg.cholesky(MM))


class Hamiltonian(NamedTuple):
    """
    Separable Hamiltonian
        H(q, p) = U(q) + K(p),    U(q) = -log π(q),    K(p) = ½ pᵀ M⁻¹ p
    U and its derivatives are stored; K and ∇K come from the mass matrix M.
    HH(qp) is the total energy.
    """

    UU: Callable[[Array], Array]  # U(qq)
    gradU: Callable[[Array], Array]  # ∇U(qq)
    hvpU: Callable[[Array, Array], Array]  # ∇²U(qq) vv
    diag_hessU: Callable[[Array], Array] | None  # diag ∇²U(qq); None unless ∇²U is diagonal
    mass: Mass  # M

    @classmethod
    def from_target(cls, target: Target, mass: Mass = IdentityMass()) -> "Hamiltonian":
        """U = -log π, so every derivative of U is minus the target's."""
        target = fill_derivatives(target)
        if target.diag_hess is None:
            diag_hessU = None
        else:

            def diag_hessU(qq: Array) -> Array:
                return -target.diag_hess(qq)

        return cls(
            UU=lambda qq: -target.logpdf(qq),
            gradU=lambda qq: -target.grad(qq),
            hvpU=lambda qq, vv: -target.hvp(qq, vv),
            diag_hessU=diag_hessU,
            mass=mass,
        )

    def KK(self, pp: Array) -> Array:
        """K(p) = ½ pᵀ M⁻¹ p."""
        return 0.5 * jnp.dot(pp, self.mass.inv_dot(pp))

    def gradK(self, pp: Array) -> Array:
        """∇K(p) = M⁻¹ p."""
        return self.mass.inv_dot(pp)

    def __call__(self, qp: QP) -> Array:
        """H(q, p) = U(q) + K(p)."""
        return self.UU(qp.qq) + self.KK(qp.pp)
