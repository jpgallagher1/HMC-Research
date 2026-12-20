"""Drift-kick-drift leapfrog and position-reduced quadrature AVF integration."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array

from chmc.datatypes import DebugInfo, IntegInfo, IntegratorConfig, PhaseState, SolveInfo
from chmc.solver import get_solver
from chmc.target import Target, complete


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class IdentityMass:
    """Identity mass without array storage."""

    @property
    def diag_vec(self) -> float:
        return 1.0

    def mv(self, vec: Array) -> Array:
        return vec

    def inv_mv(self, vec: Array) -> Array:
        return vec

    def sqrt_mv(self, std_norm: Array) -> Array:
        return std_norm


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DiagMass:
    """Positive diagonal entries of the mass matrix."""

    diag: Array

    @property
    def diag_vec(self) -> Array:
        return self.diag

    def mv(self, vec: Array) -> Array:
        return self.diag * vec

    def inv_mv(self, vec: Array) -> Array:
        return vec / self.diag

    def sqrt_mv(self, std_norm: Array) -> Array:
        return jnp.sqrt(self.diag) * std_norm


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DenseMass:
    """Lower Cholesky factor of a symmetric positive definite mass matrix."""

    chol: Array

    @property
    def diag_vec(self) -> None:
        return None

    def mv(self, vec: Array) -> Array:
        return self.chol @ (self.chol.T @ vec)

    def inv_mv(self, vec: Array) -> Array:
        return jsp.linalg.cho_solve((self.chol, True), vec)

    def sqrt_mv(self, std_norm: Array) -> Array:
        return self.chol @ std_norm


Mass = IdentityMass | DiagMass | DenseMass


def identity_mass() -> IdentityMass:
    """Use a unit mass in every coordinate."""
    return IdentityMass()


def diag_mass(diag: Array) -> DiagMass:
    """Build a mass from positive diagonal entries."""
    return DiagMass(jnp.asarray(diag))


def dense_mass(mat: Array) -> DenseMass:
    """Factor the mass once for solves and sampling."""
    return DenseMass(jnp.linalg.cholesky(mat))


class SeparableSystem(NamedTuple):
    """Potential and its derivatives, with a default momentum covariance."""

    pot: Callable[[Array], Array]
    grad_pot: Callable[[Array], Array]
    hvp_pot: Callable[[Array, Array], Array]
    hess_diag_pot: Callable[[Array], Array] | None
    mass: Mass

    @classmethod
    def from_target(cls, target: Target, mass: Mass = identity_mass()) -> "SeparableSystem":
        """Negate the log density and derivatives. hess_diag certifies diagonality."""
        target = complete(target)
        diagonal = None if target.hess_diag is None else lambda pos: -target.hess_diag(pos)
        return cls(
            lambda pos: -target.logpdf(pos),
            lambda pos: -target.grad(pos),
            lambda pos, vec: -target.hvp(pos, vec),
            diagonal,
            mass,
        )

    def kinetic(self, mom: Array, mass: Mass | None = None) -> Array:
        """Compute half the squared inverse-mass norm."""
        mass = self.mass if mass is None else mass
        return 0.5 * jnp.dot(mom, mass.inv_mv(mom))

    def energy(self, state: PhaseState, mass: Mass | None = None) -> Array:
        """Return the Hamiltonian at one phase point."""
        return self.pot(state.pos) + self.kinetic(state.mom, mass)


def gauss_legendre01(n_pts: int) -> tuple[Array, Array]:
    """Map Gauss-Legendre nodes and weights from [-1, 1] to [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_pts)
    return jnp.asarray(0.5 * (nodes + 1.0)), jnp.asarray(0.5 * weights)


def _segment(pos0, pos1, nodes):
    """Return shape (n_pts, dim) positions along the line segment."""
    times = nodes.astype(pos0.dtype)[:, None]
    return (1.0 - times) * pos0 + times * pos1


def avf_gbar(
    sys: SeparableSystem, pos0: Array, pos1: Array, nodes: Array, weights: Array
) -> Array:
    """Compute the quadrature average of the potential gradient."""
    gradients = jax.vmap(sys.grad_pot)(_segment(pos0, pos1, nodes))
    return weights.astype(pos0.dtype) @ gradients


def avf_matvec(
    sys: SeparableSystem,
    mass: Mass,
    tau: float | Array,
    pos0: Array,
    pos1: Array,
    nodes: Array,
    node_weights: Array,
) -> Callable[[Array], Array]:
    """Return the symmetric operator M + tau**2/2 times a weighted Hessian sum."""
    points = _segment(pos0, pos1, nodes)
    factors = node_weights.astype(pos0.dtype)

    def matvec(vec: Array) -> Array:
        products = jax.vmap(sys.hvp_pot, in_axes=(0, None))(points, vec)
        return mass.mv(vec) + (0.5 * tau**2) * (factors @ products)

    return matvec


def avf_logdet(
    sys: SeparableSystem,
    mass: Mass,
    tau: float | Array,
    pos0: Array,
    pos1: Array,
    nodes: Array,
    weights: Array,
) -> tuple[Array, Array]:
    """Return log absolute determinant and sign of the implicit quadrature map.

    At a finite iterate this estimates the root-map correction. It does not
    differentiate the solver's stopping rule or truncated update sequence.
    """
    if nodes.size == 1:
        return jnp.zeros((), pos0.dtype), jnp.ones((), pos0.dtype)
    points = _segment(pos0, pos1, nodes)
    factors = jnp.stack((weights * (1.0 - nodes), weights * nodes)).astype(pos0.dtype)
    factors = 0.5 * tau**2 * factors
    if sys.hess_diag_pot is not None and mass.diag_vec is not None:
        diagonals = mass.diag_vec + factors @ jax.vmap(sys.hess_diag_pot)(points)
        signs = jnp.prod(jnp.sign(diagonals), axis=1)
        # Subtract per coordinate before summing to limit cancellation.
        logs = jnp.log(jnp.abs(diagonals))
        return jnp.sum(logs[0] - logs[1]), signs[0] * signs[1]

    def columns(vec):
        # Share the node HVPs between numerator and denominator.
        products = jax.vmap(sys.hvp_pot, in_axes=(0, None))(points, vec)
        return mass.mv(vec) + factors @ products

    matrices = jax.vmap(columns, out_axes=2)(jnp.eye(pos0.size, dtype=pos0.dtype))
    signs, logs = jnp.linalg.slogdet(matrices)
    return logs[0] - logs[1], signs[0] * signs[1]


def leapfrog_step(
    sys: SeparableSystem, state: PhaseState, tau: float | Array, mass: Mass
) -> PhaseState:
    """Drift half a step, kick once, then drift another half step."""
    half = state.pos + 0.5 * tau * mass.inv_mv(state.mom)
    mom = state.mom - tau * sys.grad_pot(half)
    return PhaseState(half + 0.5 * tau * mass.inv_mv(mom), mom)


def avf_step(
    sys: SeparableSystem,
    state: PhaseState,
    tau: float | Array,
    mass: Mass,
    solver_fn: Callable,
    nodes: Array,
    weights: Array,
    compute_logdet: bool = False,
    *,
    residual_norm: str | None = None,
) -> tuple[PhaseState, SolveInfo, Array, Array]:
    """Solve for position and reuse the terminal averaged force for momentum.

    For e = position - fixed point map, choose position (||e||), scaled
    (||M e||) or mass (sqrt(e.T M e)). They coincide for identity mass.
    """
    if residual_norm is None:
        residual_norm = solver_fn.config.residual_norm
    if residual_norm is None and isinstance(mass, IdentityMass):
        residual_norm = "position"
    if residual_norm not in ("position", "scaled", "mass"):
        raise ValueError("Choose residual_norm='position', 'scaled' or 'mass' for AVF")
    pos0, mom0 = state
    predictor = pos0 + tau * mass.inv_mv(mom0)
    factor = 0.5 * tau**2
    node_weights = weights * nodes

    def evaluate(pos1):
        force = avf_gbar(sys, pos0, pos1, nodes, weights)
        # Evaluate the same defect for every algorithm. XLA eliminates unused branches.
        mapped = predictor - factor * mass.inv_mv(force)
        residual = mass.mv(pos1 - pos0) - tau * mom0 + factor * force
        if residual_norm == "scaled":
            norm = jnp.linalg.norm(residual)
        else:
            defect = pos1 - mapped
            if residual_norm == "mass":
                norm = jnp.sqrt(jnp.dot(defect, mass.mv(defect)))
            else:
                norm = jnp.linalg.norm(defect)
        value = mapped if solver_fn.uses_fixed_point else residual
        return value, norm, force

    def matvec_at(pos1):
        return avf_matvec(sys, mass, tau, pos0, pos1, nodes, node_weights)

    precond_at = None
    if mass.diag_vec is not None and sys.hess_diag_pot is not None:

        def precond_at(pos1):
            diagonals = jax.vmap(sys.hess_diag_pot)(_segment(pos0, pos1, nodes))
            diag = mass.diag_vec + factor * (node_weights.astype(pos0.dtype) @ diagonals)
            return lambda vec: vec / diag

    pos1, info, force = solver_fn(evaluate, matvec_at, predictor, precond_at)
    result = PhaseState(pos1, mom0 - tau * force)
    if compute_logdet:
        logdet, sign = avf_logdet(sys, mass, tau, pos0, pos1, nodes, weights)
    else:
        logdet, sign = jnp.zeros((), pos0.dtype), jnp.ones((), pos0.dtype)
    return result, info, logdet, sign


def build_integrator(sys: SeparableSystem, config: IntegratorConfig) -> Callable:
    """Bind algorithm choices. Only the debug scan needs a concrete step count."""
    if config.integrator == "avf":
        solver_fn = get_solver(config)
        nodes, weights = gauss_legendre01(config.n_pts)

        def step(state, tau, mass):
            return avf_step(sys, state, tau, mass, solver_fn, nodes, weights, config.logdet)

    elif config.integrator == "leapfrog" and config.solver is None:

        def step(state, tau, mass):
            zero = jnp.zeros((), state.pos.dtype)
            info = SolveInfo(jnp.int32(0), zero, jnp.asarray(True))
            return leapfrog_step(sys, state, tau, mass), info, zero, jnp.ones_like(zero)

    else:
        raise ValueError(
            f"Invalid integrator/solver pair: {config.integrator}, {config.solver}"
        )

    def integrate(
        state: PhaseState,
        tau: float | Array | None = None,
        n_steps: int | Array | None = None,
        mass: Mass | None = None,
    ) -> tuple[PhaseState, IntegInfo | DebugInfo]:
        """Integrate with dynamic parameters or collect a static-length trajectory."""
        tau = jnp.asarray(config.tau if tau is None else tau, dtype=state.pos.dtype)
        n_steps = config.n_steps if n_steps is None else n_steps
        mass = sys.mass if mass is None else mass
        if config.debug:

            def record(current, _):
                result, info, logdet, sign = step(current, tau, mass)
                return result, (result, info, logdet, sign)

            final, (traj, info, logs, signs) = jax.lax.scan(record, state, None, length=n_steps)
            return final, DebugInfo(traj, info, jnp.sum(logs), logs, signs)

        def advance(_, carry):
            current, summary = carry
            result, info, logdet, _ = step(current, tau, mass)
            return result, IntegInfo(
                summary.total_iters + info.n_iter,
                jnp.maximum(summary.max_resid, info.resid_norm),
                summary.all_converged & info.converged,
                summary.logdet + logdet,
            )

        zero = jnp.zeros((), state.pos.dtype)
        initial = IntegInfo(jnp.int32(0), zero, jnp.asarray(True), zero)
        return jax.lax.fori_loop(0, n_steps, advance, (state, initial))

    return integrate
