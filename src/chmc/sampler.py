"""
Description:
    MCMC samplers: one HMC/CHMC transition kernel for leapfrog and AVF proposals.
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

from chmc.datatypes import QP, ChainState, IntegratorConfig, SampleRecord
from chmc.hamiltonian import Hamiltonian, IdentityMass, Mass
from chmc.integrator import build_integrator


def draw_momentum(qq: Array, key: Array, mass: Mass = IdentityMass()) -> Array:
    """p ~ N(0, M) with the shape and dtype of qq: p = L z, L Lᵀ = M, z ~ N(0, I)."""
    zz = jr.normal(key, shape=qq.shape, dtype=qq.dtype)
    return mass.sqrt_dot(zz)


def accept_reject(
    delta_H: float | Array,
    key: Array,
    logdet: float | Array = 0.0,
    valid: bool | Array = True,
) -> Array:
    """
    Metropolis-Hastings in log space, delta_H = H(proposal) - H(start):
        accept  iff  valid  and  log u <= min(0, -delta_H + log|det J|),   u ~ U(0, 1)
    """
    delta_H = jnp.asarray(delta_H)
    dtype = jnp.result_type(delta_H, 1.0)
    log_u = jnp.log(jr.uniform(key, shape=(), dtype=dtype))
    log_alpha = jnp.minimum(
        jnp.zeros((), dtype=dtype), -delta_H + jnp.asarray(logdet, dtype=dtype)
    )
    return jnp.asarray(valid, dtype=jnp.bool_) & (log_u <= log_alpha)


def init_chain(HH: Hamiltonian, init: Array | QP | ChainState) -> ChainState:
    """
    Starting ChainState from a position qq, a QP, or an existing ChainState.
    A bare position starts with zero momentum. U(qq) is evaluated once, here.
    """
    if isinstance(init, ChainState):
        return init
    if isinstance(init, QP):
        qp = QP(jnp.asarray(init.qq), jnp.asarray(init.pp))
    else:
        qq = jnp.asarray(init)
        qp = QP(qq, jnp.zeros_like(qq))
    return ChainState(qp, HH.UU(qp.qq))


def build_kernel(
    HH: Hamiltonian, config: IntegratorConfig
) -> Callable[[ChainState, Array], tuple[ChainState, SampleRecord]]:
    """
    One HMC/CHMC transition, written as a jax.lax.scan body:
        kernel(state, key) -> (next state, SampleRecord)
    1. draw p0 ~ N(0, M)
    2. integrate (q0, p0) to the proposal (q*, p*)
    3. accept with probability min(1, exp(-ΔH + log|det J|)), ΔH = H(q*, p*) - H(q0, p0).
       Non-finite proposals are always rejected, unconverged ones when
       config.reject_unconverged.
    U(q0) comes from the state, so each transition evaluates U once, at q*.
    The next state keeps p* if accepted and p0 if rejected.
    """
    if config.debug:
        raise ValueError("build_kernel needs config.debug=False")
    integrate = build_integrator(HH, config)

    def kernel(state: ChainState, key: Array) -> tuple[ChainState, SampleRecord]:
        key_accept, key_draw = jr.split(key)

        # Resample momentum
        qq0 = state.qp.qq
        pp0 = draw_momentum(qq0, key_draw, HH.mass)
        qp0 = QP(qq0, pp0)
        H0 = state.U0 + HH.KK(pp0)

        # Integrate
        qp_star, info = integrate(qp0)
        U_star = HH.UU(qp_star.qq)
        H_star = U_star + HH.KK(qp_star.pp)
        delta_H = H_star - H0

        # Accept/reject
        finite = (
            jnp.all(jnp.isfinite(qp_star.qq))
            & jnp.all(jnp.isfinite(qp_star.pp))
            & jnp.isfinite(U_star)
            & jnp.isfinite(delta_H)
            & jnp.isfinite(info.logdet)
        )
        valid = finite & info.all_converged if config.reject_unconverged else finite
        accepted = accept_reject(delta_H, key_accept, info.logdet, valid=valid)

        qp_next = QP(
            jnp.where(accepted, qp_star.qq, qp0.qq),
            jnp.where(accepted, qp_star.pp, qp0.pp),
        )
        state_next = ChainState(qp_next, jnp.where(accepted, U_star, state.U0))
        record = SampleRecord(
            qp_next,
            delta_H,
            accepted,
            finite,
            info.logdet,
            info.total_iters,
            info.max_resid,
            info.all_converged,
        )
        return state_next, record

    return kernel


def sample(
    HH: Hamiltonian,
    config: IntegratorConfig,
    init: Array | QP | ChainState,
    keys: Array,
) -> SampleRecord:
    """Run one chain, one transition per key; returns the SampleRecords stacked."""
    state0 = init_chain(HH, init)
    kernel = build_kernel(HH, config)
    _, records = jax.lax.scan(kernel, state0, keys)
    return records


def extract_positions(records: SampleRecord, accepted_only: bool = False) -> Array:
    """Positions qq, shape (n_samples, dim); only accepted transitions if accepted_only."""
    if accepted_only:
        return records.qp.qq[records.accepted]
    return records.qp.qq


def extract_momenta(records: SampleRecord, accepted_only: bool = False) -> Array:
    """Momenta pp, shape (n_samples, dim); only accepted transitions if accepted_only."""
    if accepted_only:
        return records.qp.pp[records.accepted]
    return records.qp.pp


def extract_energy(records: SampleRecord, accepted_only: bool = False) -> Array:
    """delta_H = H(proposal) - H(start), shape (n_samples,); only accepted if accepted_only."""
    if accepted_only:
        return records.delta_H[records.accepted]
    return records.delta_H
