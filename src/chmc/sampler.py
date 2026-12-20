"""Separable HMC/CHMC kernels with cached potentials and finite/convergence guards."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from chmc.datatypes import ChainCarry, IntegratorConfig, PhaseState, SampleRecord
from chmc.integrator import Mass, SeparableSystem, build_integrator, identity_mass


def draw_momentum(pos: Array, key: Array, mass: Mass = identity_mass()) -> Array:
    """Draw momentum mom ~ N(0, mass) matching the shape and dtype of pos."""
    std_norm = jr.normal(key, shape=pos.shape, dtype=pos.dtype)
    return mass.sqrt_mv(std_norm)


def accept_reject(
    delta_h: float | Array,
    key: Array,
    logdet: float | Array = 0.0,
    valid: bool | Array = True,
) -> Array:
    """Evaluate Metropolis-Hastings acceptance in log space for delta_h = H_prop - H_init."""
    delta_arr = jnp.asarray(delta_h)
    dtype = jnp.result_type(delta_arr, 1.0)
    log_uni = jnp.log(jr.uniform(key, shape=(), dtype=dtype))
    log_alpha = jnp.minimum(
        jnp.zeros((), dtype=dtype), -delta_arr + jnp.asarray(logdet, dtype=dtype)
    )
    return jnp.asarray(valid, dtype=jnp.bool_) & (log_uni <= log_alpha)


def init_chain(sys: SeparableSystem, init: Array | PhaseState | ChainCarry) -> ChainCarry:
    """Construct an initial chain carry with cached potential U(pos)."""
    if isinstance(init, ChainCarry):
        return init
    if isinstance(init, PhaseState):
        state = PhaseState(jnp.asarray(init.pos), jnp.asarray(init.mom))
    else:
        pos = jnp.asarray(init)
        state = PhaseState(pos, jnp.zeros_like(pos))
    return ChainCarry(state, sys.pot(state.pos))


def build_kernel(
    sys: SeparableSystem, config: IntegratorConfig
) -> Callable[[ChainCarry, Array], tuple[ChainCarry, SampleRecord]]:
    """Build a single-transition MCMC kernel carrying cached potential and diagnostics."""
    if config.debug:
        raise ValueError("build_kernel requires config.debug=False")
    integrate = build_integrator(sys, config)

    def kernel(carry: ChainCarry, key: Array) -> tuple[ChainCarry, SampleRecord]:
        accept_key, mom_key = jr.split(key)
        mom0 = draw_momentum(carry.state.pos, mom_key, sys.mass)
        start_state = PhaseState(carry.state.pos, mom0)
        energy0 = carry.pot + sys.kinetic(mom0)

        prop_state, info = integrate(start_state)
        prop_pot = sys.pot(prop_state.pos)
        energy_star = prop_pot + sys.kinetic(prop_state.mom)
        delta_h = energy_star - energy0

        finite = (
            jnp.all(jnp.isfinite(prop_state.pos))
            & jnp.all(jnp.isfinite(prop_state.mom))
            & jnp.isfinite(prop_pot)
            & jnp.isfinite(delta_h)
            & jnp.isfinite(info.logdet)
        )
        valid = finite & info.all_converged if config.reject_unconverged else finite
        accepted = accept_reject(delta_h, accept_key, info.logdet, valid=valid)

        next_state = PhaseState(
            jnp.where(accepted, prop_state.pos, start_state.pos),
            jnp.where(accepted, prop_state.mom, start_state.mom),
        )
        next_pot = jnp.where(accepted, prop_pot, carry.pot)
        next_carry = ChainCarry(next_state, next_pot)
        record = SampleRecord(
            next_state,
            delta_h,
            accepted,
            finite,
            info.logdet,
            info.total_iters,
            info.max_resid,
            info.all_converged,
        )
        return next_carry, record

    return kernel


def sample(
    sys: SeparableSystem,
    config: IntegratorConfig,
    init: Array | PhaseState | ChainCarry,
    keys: Array,
) -> SampleRecord:
    """Run a chain over an array of per-step PRNG keys and return stacked SampleRecords."""
    carry0 = init_chain(sys, init)
    kernel = build_kernel(sys, config)
    _, records = jax.lax.scan(kernel, carry0, keys)
    return records


def extract_positions(records: SampleRecord, accepted_only: bool = False) -> Array:
    """Return positions with shape (n_samples, dim), optionally filtered to accepted steps."""
    if accepted_only:
        return records.state.pos[records.accepted]
    return records.state.pos


def extract_momenta(records: SampleRecord, accepted_only: bool = False) -> Array:
    """Return momenta with shape (n_samples, dim), optionally filtered to accepted steps."""
    if accepted_only:
        return records.state.mom[records.accepted]
    return records.state.mom


def extract_energy(records: SampleRecord, accepted_only: bool = False) -> Array:
    """Return delta_h = H_prop - H_init, optionally filtered to accepted steps."""
    if accepted_only:
        return records.delta_h[records.accepted]
    return records.delta_h
