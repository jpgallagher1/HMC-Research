"""Numerical oracles for v3 targets, separable proposals, samplers and ODE models."""

from math import gamma
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np
import pytest

import chmc
from chmc.datatypes import IntegratorConfig, PhaseState, build_configs, config_for
from chmc.integrator import (
    SeparableSystem,
    avf_logdet,
    avf_matvec,
    avf_step,
    build_integrator,
    dense_mass,
    diag_mass,
    gauss_legendre01,
    identity_mass,
)
from chmc.metrics import (
    accept_rate,
    build_sw1,
    build_sw1_prefix,
    cov,
    cov_diag,
    masked_cov_diag,
    max_diff,
    max_trace_diff,
    w1_1d,
)
from chmc.model import Model, Param, interval, positive, real
from chmc.ode import ODE, solve
from chmc.sampler import build_kernel, extract_energy, extract_momenta, extract_positions
from chmc.sampler import init_chain, sample
from chmc.solver import anderson, fpi, get_solver, newton_dense, newton_krylov
from chmc.target import Target, banana, complete, funnel, gaussian, gmm, max_tau
from chmc.target import p_chi, p_gauss, tridiag_prec
from scripts.lotka_volterra import lv_model

jax.config.update("jax_enable_x64", True)
data_dir = Path(__file__).with_name("data")


def target_oracle(family):
    """Return a target, an interior position, and an independent log-density formula."""
    pos = jnp.array([0.65, -0.8])
    if family == "gaussian":
        prec = jnp.array([[2.1, -0.4], [-0.4, 1.3]])
        return gaussian(prec=prec), pos, lambda xx: -0.5 * xx @ prec @ xx
    if family == "p_gauss":
        return p_gauss(2, 3.5), pos, lambda xx: -jnp.linalg.norm(xx, ord=3.5)**3.5 / 3.5
    if family == "p_chi":
        return p_chi(7, 4), pos[:1], lambda xx: 6 * jnp.log(xx[0]) - xx[0]**4 / 4
    if family == "funnel":
        def funnel_reference(xx):
            neck = jsp.stats.norm.logpdf(xx[0], scale=1.7)
            return neck + jsp.stats.norm.logpdf(xx[1:], scale=jnp.exp(xx[0] / 2)).sum()

        return funnel(3, sigma=1.7), jnp.array([0.4, -0.7, 1.1]), funnel_reference
    if family == "gmm":
        weights = jnp.array([[0.25, 0.75], [0.6, 0.4]])
        locs = jnp.array([[-0.4, 0.2], [-0.2, 0.5]])
        scales = jnp.array([[0.3, 0.5], [0.7, 0.6]])

        def mixture_reference(xx):
            components = jsp.stats.norm.pdf(xx[:, None], locs, scales)
            return jnp.log(jnp.sum(weights * components, axis=1)).sum()

        return gmm(weights, locs, scales), pos, mixture_reference

    def banana_reference(xx):
        offset = xx[0] + 0.7
        center = 0.3 - 1.05 * offset + offset**2
        return -offset**2 - (xx[1] - center)**2

    return banana(x0=-0.7, y0=0.3, rho=0.25), pos, banana_reference


@pytest.mark.parametrize("family", ["gaussian", "p_gauss", "p_chi", "funnel", "gmm", "banana"])
def test_target_derivatives_and_diagonal_structure(family):
    target, pos, reference = target_oracle(family)
    target = complete(target)
    vec = jnp.linspace(-0.6, 0.8, pos.size)
    expected_grad = jax.grad(reference)(pos)
    expected_hess = jax.hessian(reference)(pos)
    shifted = pos + 0.1
    np.testing.assert_allclose(
        target.logpdf(shifted) - target.logpdf(pos), reference(shifted) - reference(pos),
        atol=2e-14,
    )
    np.testing.assert_allclose(target.grad(pos), expected_grad, atol=3e-14)
    np.testing.assert_allclose(target.hvp(pos, vec), expected_hess @ vec, atol=5e-14)
    if family in ("p_gauss", "p_chi", "gmm"):
        np.testing.assert_allclose(jnp.diag(target.hess_diag(pos)), expected_hess, atol=4e-14)
    else:
        assert target.hess_diag is None


def test_gaussian_representations_and_stability_limit():
    prec = tridiag_prec(3, 0.25)
    expected = np.array([[1, 0.25, 0], [0.25, 1, 0.25], [0, 0.25, 1]])
    np.testing.assert_array_equal(prec, expected)
    assert float(max_tau(prec)) == pytest.approx(2 / np.sqrt(np.linalg.eigvalsh(expected)[-1]))
    pos = jnp.array([-0.3, 0.5, 1.1])
    for target in (gaussian(prec=prec), gaussian(cov=jnp.linalg.inv(prec)),
                   gaussian(dim=3, prec_mv=lambda vec: prec @ vec)):
        np.testing.assert_allclose(target.grad(pos), -expected @ pos, atol=1e-14)
    np.testing.assert_array_equal(gaussian(dim=3).hess_diag(pos), -np.ones(3))
    np.testing.assert_allclose(gaussian(cov=jnp.array([1.0, 2.0, 0.5])).hess_diag(pos),
                               [-1.0, -0.5, -2.0])


def test_positive_p_chi_radius_moments_and_mode():
    dof, power, count = 7, 4, 16384
    target = p_chi(dof, power)
    draws = np.asarray(target.sample(jr.key(31), count))
    assert draws.shape == (count, 1) and np.all(draws > 0)
    assert jnp.isneginf(target.logpdf(jnp.array([-0.25])))
    np.testing.assert_allclose(target.mode, [(dof - 1)**(1 / power)])
    np.testing.assert_allclose(target.grad(target.mode), 0.0, atol=1e-14)

    def moment(order):
        return power**(order / power) * gamma((dof + order) / power) / gamma(dof / power)

    for order in (1, 2):
        stderr = np.sqrt((moment(2 * order) - moment(order)**2) / count)
        assert np.mean(draws**order) == pytest.approx(moment(order), abs=6 * stderr)


def test_banana_samples_recover_independent_normal_coordinates():
    count = 16384
    target = banana(x0=-0.7, y0=0.3, rho=0.25)
    draws = np.asarray(target.sample(jr.key(12), count))
    assert draws.shape == (count, 2)
    np.testing.assert_allclose(target.mode, [-0.7, 0.3])
    np.testing.assert_allclose(target.grad(target.mode), 0.0, atol=2e-14)
    offset = draws[:, 0] + 0.7
    noise = draws[:, 1] - 0.3 + 1.05 * offset - offset**2
    whitened = np.column_stack((offset, noise))
    tolerance = 6 * np.sqrt(0.5 / count)
    np.testing.assert_allclose(whitened.mean(axis=0), 0.0, atol=tolerance)
    np.testing.assert_allclose(np.cov(whitened.T), 0.5 * np.eye(2), atol=tolerance)


def test_config_grid_and_phase_leaves():
    state = PhaseState(jnp.ones((2, 3)), jnp.zeros((2, 3)))
    assert state.dim == 3 and len(jax.tree.leaves(state)) == 2
    configs = build_configs(iter([0.3, 0.5]), iter([1.0, 1.5]))
    assert [[item.n_steps for item in row] for row in configs] == [[3, 2], [5, 3]]
    for row in configs:
        for item in row:
            assert item.horizon == item.tau * item.n_steps
            assert item.reject_unconverged


@pytest.mark.parametrize("kind", ["identity", "diagonal", "dense"])
def test_mass_actions_and_energy(kind):
    if kind == "identity":
        matrix = jnp.eye(2)
        mass = identity_mass()
    elif kind == "diagonal":
        matrix = jnp.diag(jnp.array([2.0, 0.65]))
        mass = diag_mass(jnp.diag(matrix))
    else:
        matrix = jnp.array([[2.0, 0.4], [0.4, 0.65]])
        mass = dense_mass(matrix)
    vec = jnp.array([-1.1, 0.4])
    np.testing.assert_allclose(mass.mv(vec), matrix @ vec, atol=2e-15)
    np.testing.assert_allclose(mass.inv_mv(vec), np.linalg.solve(matrix, vec), atol=3e-15)
    root = jax.vmap(mass.sqrt_mv)(jnp.eye(vec.size)).T
    np.testing.assert_allclose(root @ root.T, matrix, atol=3e-15)
    system = SeparableSystem.from_target(gaussian(dim=2), mass)
    state = PhaseState(jnp.array([0.5, -1.3]), vec)
    expected = 0.5 * (state.pos @ state.pos + vec @ np.linalg.solve(matrix, vec))
    np.testing.assert_allclose(system.energy(state, mass), expected, atol=3e-15)


def quartic_force(left, right):
    """Integral of the cubic force along one coordinate segment, including equal endpoints."""
    return 0.25 * (left + right) * (left**2 + right**2)


def quartic_fixture():
    return PhaseState(jnp.array([0.7, -0.4, 1.2]), jnp.array([0.3, 0.6, -0.1]))


def one_step_config(method, tau=0.25, **options):
    defaults = dict(tol=2e-13, max_iter=100, aa_hist=3, lin_tol=1e-14, n_pts=3)
    defaults.update(options)
    return config_for(method, tau=tau, horizon=tau, n_steps=1, **defaults)


def test_standalone_anderson_matches_frozen_quartic_fixed_point():
    initial, tau = quartic_fixture(), 0.25
    predictor = initial.pos + tau * initial.mom

    def fixed_point(pos):
        return predictor - 0.5 * tau**2 * quartic_force(initial.pos, pos)

    sol, info = anderson(fixed_point, predictor, aa_hist=3, aa_beta=1.0, tol=1e-14, max_iter=100)
    assert info.converged and info.n_iter > 0
    np.testing.assert_allclose(sol, np.load(data_dir / "aa_jaxopt_step.npy"), rtol=0, atol=2e-14)
    assert float(info.resid_norm) == pytest.approx(float(jnp.linalg.norm(fixed_point(sol) - sol)),
                                                   abs=2e-16)


@pytest.mark.parametrize("method", ["FPI", "AA", "Newton", "NewtonGMRES", "NewtonDense"])
def test_all_solvers_against_quartic_phase_step_and_energy_defect(method):
    initial = quartic_fixture()
    system = SeparableSystem.from_target(p_gauss(3, 4))
    mass = identity_mass()
    config = one_step_config(method)
    final, info = build_integrator(system, config)(initial)
    expected = np.load(data_dir / "aa_jaxopt_step.npy")
    np.testing.assert_allclose(final.pos, expected, rtol=0, atol=4e-13)
    expected_mom = initial.mom - config.tau * quartic_force(initial.pos, expected)
    np.testing.assert_allclose(final.mom, expected_mom, rtol=0, atol=4e-13)
    assert info.all_converged and 0 < info.total_iters <= config.max_iter
    force = quartic_force(initial.pos, final.pos)
    defect = final.pos - initial.pos - config.tau * (initial.mom + final.mom) / 2
    assert float(info.max_resid) == pytest.approx(float(jnp.linalg.norm(defect)), abs=4e-16)
    delta_h = system.energy(final, mass) - system.energy(initial, mass)
    assert float(delta_h) == pytest.approx(float(force @ defect), abs=1e-15)
    assert abs(delta_h) <= jnp.linalg.norm(force) * config.tol + 1e-15


@pytest.mark.parametrize("method", ["fpi", "aa", "newton_cg", "newton_gmres", "newton_dense"])
def test_terminal_residual_at_zero_or_capped_updates(method):
    def mapped(xx):
        return 0.4 * jnp.sin(xx)

    def residual(xx):
        return xx - mapped(xx)

    def matvec_at(xx):
        return lambda vec: (1 - 0.4 * jnp.cos(xx)) * vec

    def run(initial):
        if method == "fpi":
            return fpi(mapped, initial, tol=1e-14, max_iter=1)
        if method == "aa":
            return anderson(mapped, initial, aa_hist=2, aa_beta=0.7, tol=1e-14, max_iter=1)
        if method == "newton_dense":
            return newton_dense(residual, matvec_at, initial, tol=1e-14, max_iter=1)
        return newton_krylov(residual, matvec_at, initial, tol=1e-14, max_iter=1,
                             linsolve=method.removeprefix("newton_"))

    for initial, expected_iters, converged in ((0.0, 0, True), (0.8, 1, False)):
        sol, info = run(jnp.array([initial]))
        assert int(info.n_iter) == expected_iters and bool(info.converged) == converged
        assert float(info.resid_norm) == pytest.approx(float(jnp.linalg.norm(residual(sol))),
                                                       abs=3e-16)
    _, info = run(jnp.array([jnp.nan]))
    assert not info.converged and not jnp.isfinite(info.resid_norm)


def test_one_linear_cg_iteration_gives_exact_jacobi_newton_correction():
    pos0, mom0 = jnp.array([-1.8, 0.55, 2.4]), jnp.array([-0.14, 0.72, 0.55])
    diagonal, tau = jnp.array([0.8, 3.4, 1.7]), 0.65
    predictor = pos0 + tau * mom0 / diagonal
    force = quartic_force(pos0, predictor)
    hess1 = (pos0**2 + 2 * pos0 * predictor + 3 * predictor**2) / 4
    expected = predictor - (0.5 * tau**2 * force) / (diagonal + 0.5 * tau**2 * hess1)
    system = SeparableSystem.from_target(p_gauss(3, 4), diag_mass(diagonal))
    config = one_step_config("Newton", tau, max_iter=1, lin_max_iter=1, residual_norm="position")
    final, info = build_integrator(system, config)(PhaseState(pos0, mom0))
    assert int(info.total_iters) == 1
    np.testing.assert_allclose(final.pos, expected, rtol=0, atol=8e-15)


def schur_case(family):
    """Use a diagonal problem and a noncommuting dense mass with an arrow Hessian."""
    if family == "p_gauss":
        mass = diag_mass(jnp.array([1.3, 0.6, 1.7]))
        target = p_gauss(3, 4)
    else:
        mass = dense_mass(jnp.array([[1.3, 0.2, -0.1], [0.2, 0.9, 0.15], [-0.1, 0.15, 1.7]]))
        target = funnel(3, 1.7)
    state = PhaseState(jnp.array([0.55, -0.75, 1.1]), jnp.array([0.6, 0.8, -0.35]))
    return SeparableSystem.from_target(target, mass), mass, state


@pytest.mark.parametrize("family", ["p_gauss", "funnel"])
def test_schur_operators_against_position_jacobians(family):
    system, mass, initial = schur_case(family)
    tau = 0.4
    pos0, pos1 = initial.pos, jnp.array([0.72, -0.41, 0.93])
    vec = jnp.array([0.5, -0.25, 0.9])
    nodes, weights = gauss_legendre01(3)
    ref_nodes, ref_weights = np.polynomial.legendre.leggauss(3)
    ref_nodes = jnp.asarray((ref_nodes + 1) / 2)
    ref_weights = jnp.asarray(ref_weights / 2)

    def averaged_force(left, right):
        points = (1 - ref_nodes[:, None]) * left + ref_nodes[:, None] * right
        return ref_weights @ jax.vmap(jax.grad(system.pot))(points)

    def position_residual(right):
        return (mass.mv(right - pos0) - tau * initial.mom
                + 0.5 * tau**2 * averaged_force(pos0, right))

    def initial_factor(left):
        return mass.mv(left) + 0.5 * tau**2 * averaged_force(left, pos1)

    for coef, jacobian in ((nodes, jax.jacfwd(position_residual)(pos1)),
                           (1 - nodes, jax.jacfwd(initial_factor)(pos0))):
        action = avf_matvec(system, mass, tau, pos0, pos1, nodes, weights * coef)
        np.testing.assert_allclose(action(vec), jacobian @ vec, rtol=0, atol=2e-14)
        np.testing.assert_allclose(jacobian, jacobian.T, rtol=0, atol=2e-15)


@pytest.mark.parametrize("family,n_pts", [("p_gauss", 3), ("funnel", 3), ("funnel", 1)])
def test_schur_logdet_against_full_phase_derivative(family, n_pts):
    system, mass, initial = schur_case(family)
    config = one_step_config("NewtonDense", 0.4, n_pts=n_pts, tol=8e-16,
                             residual_norm="position")
    nodes, weights = gauss_legendre01(n_pts)
    solver = get_solver(config)

    def step(state):
        return avf_step(system, state, config.tau, mass, solver, nodes, weights,
                        residual_norm="position")

    def flat_step(values):
        pos, mom = jnp.split(values, 2)
        state, _, _, _ = step(PhaseState(pos, mom))
        return jnp.concatenate(state)

    final, info, _, _ = step(initial)
    assert info.converged
    jacobian = jax.jacfwd(flat_step)(jnp.concatenate(initial))
    expected_sign, expected_logdet = np.linalg.slogdet(np.asarray(jacobian))
    logdet, sign = avf_logdet(system, mass, config.tau, initial.pos, final.pos, nodes, weights)
    assert float(sign) == expected_sign
    assert float(logdet) == pytest.approx(expected_logdet, abs=2e-14)
    if n_pts == 1:
        assert float(logdet) == 0.0
    else:
        assert abs(expected_logdet) > 1e-5


@pytest.mark.parametrize("diagonal", [True, False])
def test_orientation_reversing_schur_factors(diagonal):
    # U=(q^2-1)^2 on [0,1] gives H0=-1 and H1=+1. At tau=2 the ratio is -1/3.
    def hess_diag(pos):
        return 4 - 12 * pos**2

    target = Target(1, lambda pos: -(pos[0]**2 - 1)**2,
                    hess_diag=hess_diag if diagonal else None)
    mass = identity_mass()
    system = SeparableSystem.from_target(target)
    nodes, weights = gauss_legendre01(3)
    logdet, sign = avf_logdet(system, mass, 2.0, jnp.zeros(1), jnp.ones(1), nodes, weights)
    assert float(sign) == -1.0
    assert float(logdet) == pytest.approx(-np.log(3.0), abs=5e-15)


def test_midpoint_shortcut_describes_implicit_map_at_an_early_exit():
    # At the origin the predictor already solves the primal equation. Its local,
    # zero-update branch has a different Jacobian from the implicit midpoint map.
    tau = 0.6
    config = one_step_config("FPI", tau, n_pts=1, logdet=True)
    integrate = build_integrator(SeparableSystem.from_target(gaussian(dim=1)), config)

    def flat_step(xx):
        return jnp.concatenate(integrate(PhaseState(xx[:1], xx[1:]))[0])

    zeros = jnp.zeros(1)
    _, info = integrate(PhaseState(zeros, zeros))
    assert info.all_converged and int(info.total_iters) == 0 and float(info.logdet) == 0
    jacobian = jax.jacfwd(flat_step)(jnp.zeros(2))
    assert np.linalg.det(np.asarray(jacobian)) == pytest.approx(1 + tau**2 / 2, abs=3e-15)


def test_debug_trajectory_aggregates_and_reverses():
    system = SeparableSystem.from_target(p_gauss(3, 4))
    initial = quartic_fixture()
    config = config_for("NewtonDense", tau=0.2, horizon=0.8, n_steps=4,
                        tol=1e-14, max_iter=12, n_pts=3, logdet=True)
    integrate = build_integrator(system, config)
    final, summary = integrate(initial)
    debug_final, detail = build_integrator(system, config._replace(debug=True))(initial)
    assert detail.traj.pos.shape == detail.traj.mom.shape == (4, 3)
    np.testing.assert_allclose(debug_final, final, atol=2e-14)
    np.testing.assert_allclose(detail.traj.pos[-1], final.pos, atol=2e-14)
    assert int(summary.total_iters) == int(detail.step_info.n_iter.sum())
    assert bool(summary.all_converged) == bool(detail.step_info.converged.all())
    assert float(summary.max_resid) == pytest.approx(float(detail.step_info.resid_norm.max()))
    np.testing.assert_allclose([summary.logdet, detail.logdet], detail.step_logdets.sum(),
                               rtol=0, atol=2e-15)
    np.testing.assert_array_equal(detail.step_signs, np.ones(config.n_steps))
    restored, reverse_info = integrate(final, tau=-config.tau)
    np.testing.assert_allclose(restored, initial, rtol=0, atol=5e-14)
    assert float(summary.logdet + reverse_info.logdet) == pytest.approx(0.0, abs=2e-14)


def test_dynamic_time_step_count_and_mass_reuse_one_jit_trace():
    system = SeparableSystem.from_target(gaussian(dim=2))
    integrate = build_integrator(system, one_step_config("LF"))
    initial = PhaseState(jnp.array([0.3, -0.8]), jnp.array([1.2, 0.4]))
    traces = []

    @jax.jit
    def advance(tau, steps, mass):
        traces.append(None)
        return integrate(initial, tau=tau, n_steps=steps, mass=mass)[0]

    for tau, steps, diagonal in ((0.1, 2, [2.0, 0.8]), (0.24, 3, [1.1, 1.3])):
        final = advance(jnp.asarray(tau), jnp.int32(steps), diag_mass(jnp.array(diagonal)))
        pos, mom = map(np.asarray, initial)
        for _ in range(steps):
            half = pos + 0.5 * tau * mom / diagonal
            mom = mom - tau * half
            pos = half + 0.5 * tau * mom / diagonal
        np.testing.assert_allclose(final, (pos, mom), atol=3e-15)
    assert len(traces) == 1


@pytest.mark.parametrize("integrator,solver", [("leapfrog", "aa"), ("avf", None),
                                                ("avf", "unknown"), ("unknown", None)])
def test_integrator_rejects_invalid_dispatch(integrator, solver):
    config = IntegratorConfig(0.1, 0.1, 1, integrator=integrator, solver=solver)
    with pytest.raises(ValueError):
        build_integrator(SeparableSystem.from_target(gaussian(dim=1)), config)


def test_leapfrog_and_hmc_frozen_positions_with_independent_keys():
    tau, steps = 0.2, 5
    cov = np.array([[1.0, 1 / 3], [1 / 3, 1.0]])
    prec = np.linalg.inv(cov)
    system = SeparableSystem.from_target(gaussian(cov=jnp.asarray(cov)))
    config = config_for("LF", tau=tau, horizon=tau * steps, n_steps=steps)
    initial_key, chain_key, _ = jr.split(jr.key(1), 3)
    initial = PhaseState(*jnp.split(jr.normal(initial_key, (4,)), 2))
    endpoint, _ = build_integrator(system, config)(initial)
    np.testing.assert_allclose(jnp.concatenate(endpoint), np.load(data_dir / "lf_traj.npy"),
                               rtol=0, atol=2e-15)

    keys = jr.split(chain_key, 4)
    records = sample(system, config, initial, keys)
    np.testing.assert_allclose(extract_positions(records), np.load(data_dir / "hmc_samples.npy"),
                               rtol=0, atol=3e-15)
    pos = np.asarray(initial.pos)
    for idx, key in enumerate(keys):
        accept_key, momentum_key = jr.split(key)
        mom = np.asarray(jr.normal(momentum_key, pos.shape))
        initial_energy = 0.5 * (pos @ prec @ pos + mom @ mom)
        proposed = pos.copy()
        for _ in range(steps):
            half = proposed + tau * mom / 2
            mom = mom - tau * (prec @ half)
            proposed = half + tau * mom / 2
        delta_h = 0.5 * (proposed @ prec @ proposed + mom @ mom) - initial_energy
        accepted = np.log(float(jr.uniform(accept_key))) <= min(0.0, -delta_h)
        assert bool(records.accepted[idx]) == accepted and bool(records.finite[idx])
        assert float(extract_energy(records)[idx]) == pytest.approx(delta_h, abs=3e-15)
        if accepted:
            pos = proposed
            np.testing.assert_allclose(extract_momenta(records)[idx], mom, atol=3e-15)
        np.testing.assert_allclose(records.state.pos[idx], pos, atol=3e-15)


def test_one_initial_and_one_proposed_potential_evaluation_per_transition():
    evaluations = []

    def logpdf(pos):
        jax.debug.callback(lambda values: evaluations.append(np.asarray(values)), pos, ordered=True)
        return -0.5 * pos @ pos

    target = Target(2, logpdf, grad=lambda pos: -pos)
    system = SeparableSystem.from_target(target)
    config = one_step_config("LF")
    initial = jnp.array([0.8, -0.3])
    keys = jr.split(jr.key(42), 3)
    records = jax.jit(lambda consumed: sample(system, config, initial, consumed))(keys)
    jax.block_until_ready(records)
    jax.effects_barrier()
    assert len(evaluations) == 1 + len(keys)
    np.testing.assert_array_equal(evaluations[0], initial)


@pytest.mark.parametrize("failure", ["force", "potential", "logdet"])
def test_nonfinite_proposal_preserves_position_and_potential(failure):
    def logpdf(pos):
        if failure == "potential":
            return jnp.where(pos[0] == 0.0, 0.0, -jnp.inf)
        return -0.5 * pos @ pos

    def grad(pos):
        return jnp.full_like(pos, jnp.nan) if failure == "force" else -pos

    def hess_diag(pos):
        return jnp.full_like(pos, jnp.nan)

    target = Target(1, logpdf, grad=grad, hess_diag=hess_diag)
    method = "FPI" if failure == "logdet" else "LF"
    config = one_step_config(method, logdet=failure == "logdet")
    system = SeparableSystem.from_target(target)
    initial = init_chain(system, jnp.zeros(1))
    key = jr.key(3)
    retained, record = build_kernel(system, config)(initial, key)
    assert not record.finite and not record.accepted
    np.testing.assert_array_equal(retained.state.pos, initial.state.pos)
    np.testing.assert_array_equal(retained.pot, initial.pot)
    np.testing.assert_array_equal(retained.state.mom, jr.normal(jr.split(key)[1], (1,)))
    if failure == "logdet":
        assert jnp.isfinite(record.delta_h) and not jnp.isfinite(record.logdet)


def test_default_rejects_unconverged_and_opt_out_uses_metropolis():
    # A constant force gives a known finite energy defect tau^2/2 at the drift predictor.
    target = Target(1, lambda pos: -pos[0], grad=lambda pos: -jnp.ones_like(pos))
    system = SeparableSystem.from_target(target)
    initial = init_chain(system, jnp.array([0.7]))
    key = jr.key(7)
    config = one_step_config("FPI", 0.1, max_iter=0)
    assert float(jr.uniform(jr.split(key)[0])) < np.exp(-0.5 * config.tau**2)
    for reject in (True, False):
        configured = config if reject else config._replace(reject_unconverged=False)
        retained, record = build_kernel(system, configured)(initial, key)
        assert record.finite and not record.all_converged and bool(record.accepted) != reject
        assert float(record.delta_h) == pytest.approx(0.5 * config.tau**2, abs=2e-15)
        assert float(retained.pot) == pytest.approx(float(retained.state.pos[0]))


def test_midpoint_and_chmc_frozen_fixtures_and_analytic_linear_system():
    tau, steps = 0.2, 5
    cov_mat = np.array([[1.0, 1 / 3], [1 / 3, 1.0]])
    system = SeparableSystem.from_target(gaussian(cov=jnp.asarray(cov_mat)))
    config = config_for(
        "NewtonDense", tau=tau, horizon=tau * steps, n_steps=steps,
        n_pts=1, tol=1e-2, max_iter=2,
    )
    initial_key, _, chmc_key = jr.split(jr.key(1), 3)
    initial = PhaseState(*jnp.split(jr.normal(initial_key, (4,)), 2))
    endpoint, info = build_integrator(system, config)(initial)
    assert info.all_converged
    np.testing.assert_allclose(
        jnp.concatenate(endpoint), np.load(data_dir / "midptNewton_traj.npy"), rtol=0, atol=2e-15
    )

    records = sample(
        system, config._replace(tol=1e-12), initial, jr.split(chmc_key, 4)
    )
    np.testing.assert_allclose(
        extract_positions(records), np.load(data_dir / "chmc_samples.npy"), rtol=0, atol=3e-15
    )
    assert extract_positions(records, accepted_only=True).shape[1] == 2
    assert extract_momenta(records, accepted_only=True).shape[1] == 2
    assert extract_energy(records, accepted_only=True).shape == (int(jnp.sum(records.accepted)),)

    # Ported analytic linear ODE test from legacy suite (scipy.linalg.expm reference).
    exact_pos = np.array([0.53286718, 0.82045343])
    exact_mom = np.array([-0.86215084, 0.50585114])
    oscillator = SeparableSystem.from_target(gaussian(prec=tridiag_prec(2, 0.05)))
    start = PhaseState(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
    for method, extra in (("LF", {}), ("NewtonDense", dict(n_pts=1, tol=1e-10, max_iter=10))):
        cfg = config_for(method, tau=0.1, horizon=1.0, n_steps=10, **extra)
        final, _ = build_integrator(oscillator, cfg)(start)
        np.testing.assert_allclose(final.pos, exact_pos, atol=5e-3)
        np.testing.assert_allclose(final.mom, exact_mom, atol=5e-3)


@pytest.mark.parametrize("kind", ["diagonal", "dense"])
def test_nonidentity_mass_requires_explicit_residual_norm(kind):
    mass = diag_mass(jnp.array([2.0, 0.5])) if kind == "diagonal" else dense_mass(
        jnp.array([[2.0, 0.2], [0.2, 0.8]])
    )
    system = SeparableSystem.from_target(p_gauss(2, 4), mass)
    initial = PhaseState(jnp.array([0.3, -0.4]), jnp.array([0.2, 0.5]))
    with pytest.raises(ValueError, match="residual_norm"):
        build_integrator(system, one_step_config("NewtonDense"))(initial)
    for norm in ("position", "scaled", "mass"):
        cfg = one_step_config("NewtonDense", residual_norm=norm)
        final, info = build_integrator(system, cfg)(initial)
        assert info.all_converged and jnp.all(jnp.isfinite(final.pos))


@pytest.mark.parametrize("grid_name", ["equal", "unequal"])
@pytest.mark.parametrize("method", ["rk4", "tsit5"])
def test_ode_solver_accuracy_gradients_and_hvps(grid_name, method):
    ts = (
        jnp.linspace(0.0, 2.0, 9)
        if grid_name == "equal"
        else jnp.array([0.0, 0.13, 0.37, 0.85, 1.4, 2.0])
    )
    y0 = jnp.array([1.2, -0.3])

    def rhs(ti, yi, args):
        rate, coupling = args
        return jnp.array([-rate * yi[0] + coupling * yi[1], -0.4 * yi[1]])

    system = ODE(rhs=rhs, n_states=2)

    def analytic(params):
        rate, coupling = params
        z1 = y0[1] * jnp.exp(-0.4 * ts)
        diff = rate - 0.4
        z0 = (
            y0[0] * jnp.exp(-rate * ts)
            + coupling * y0[1] * (jnp.exp(-0.4 * ts) - jnp.exp(-rate * ts)) / diff
        )
        return jnp.stack((z0, z1), axis=1)

    def objective(params):
        ys = solve(system, y0, ts, args=params, method=method, dt=0.05)
        return jnp.sum(ys**2 * jnp.array([1.0, 0.5]))

    def ref_objective(params):
        ys = analytic(params)
        return jnp.sum(ys**2 * jnp.array([1.0, 0.5]))

    params = jnp.array([0.9, 0.3])
    vec = jnp.array([0.6, -0.7])
    tol = 1e-6 if method == "rk4" else 1e-5
    np.testing.assert_allclose(objective(params), ref_objective(params), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        jax.grad(objective)(params), jax.grad(ref_objective)(params), rtol=tol, atol=tol
    )
    actual_hvp = jax.jvp(jax.grad(objective), (params,), (vec,))[1]
    ref_hvp = jax.jvp(jax.grad(ref_objective), (params,), (vec,))[1]
    np.testing.assert_allclose(actual_hvp, ref_hvp, rtol=5 * tol, atol=5 * tol)


def test_rk4_fourth_order_convergence():
    ts = jnp.array([0.0, 1.0, 2.0])
    y0 = jnp.array([1.0])
    system = ODE(rhs=lambda ti, yi, args: args * yi, n_states=1)
    rate = jnp.array(-1.3)
    exact = jnp.exp(rate * ts)[:, None]
    err_coarse = float(jnp.max(jnp.abs(solve(system, y0, ts, rate, "rk4", dt=0.1) - exact)))
    err_fine = float(jnp.max(jnp.abs(solve(system, y0, ts, rate, "rk4", dt=0.05) - exact)))
    ratio = err_coarse / err_fine
    assert 14.0 < ratio < 18.0


@pytest.mark.parametrize(
    "constraint,phi",
    [
        (real(), jnp.array([-1.2, 0.0, 2.3])),
        (positive(), jnp.array([-0.8, 0.2, 1.4])),
        (interval(-2.0, 3.5), jnp.array([-1.5, 0.1, 1.8])),
        (interval(jnp.array([-1.0, 0.0]), jnp.array([2.0, 5.0])), jnp.array([0.4, -0.9])),
    ],
)
def test_constraints_roundtrip_and_log_jacobian(constraint, phi):
    theta = constraint.constrain(phi)
    np.testing.assert_allclose(constraint.unconstrain(theta), phi, rtol=0, atol=3e-14)
    jac = jax.jacfwd(constraint.constrain)(phi)
    _, expected_log_jac = jnp.linalg.slogdet(jac)
    np.testing.assert_allclose(constraint.log_jac(phi), expected_log_jac, rtol=0, atol=3e-14)


def test_model_packing_and_generated_quantities():
    model = Model(
        params=(
            Param("mu", shape=(), constraint=real()),
            Param("scale", shape=(2,), constraint=positive()),
            Param("corr", shape=(2,), constraint=interval(-1.0, 1.0)),
        ),
        data=jnp.array([0.5, -0.2]),
        log_prior=lambda theta: (
            -0.5 * theta["mu"] ** 2
            - 0.5 * jnp.sum((jnp.log(theta["scale"])) ** 2)
            - jnp.sum(jnp.log(theta["scale"]))
            - 0.5 * jnp.sum(theta["corr"] ** 2)
        ),
        log_lik=lambda theta, obs: -0.5 * jnp.sum(((obs - theta["mu"]) / theta["scale"]) ** 2),
        generated=lambda theta, obs: theta["mu"] + jnp.sum(theta["corr"] * obs),
    )
    assert model.dim == 5
    phi = jnp.array([0.3, -0.4, 0.7, -0.6, 1.1])
    theta = model.constrain(phi)
    np.testing.assert_allclose(model.unconstrain(theta), phi, rtol=0, atol=3e-14)
    assert float(model.generate(phi)) == pytest.approx(
        float(theta["mu"] + jnp.sum(theta["corr"] * model.data)), abs=1e-15
    )


def build_lv_chmc_target(ts, hare, lynx, method="tsit5", dt=0.02):
    mean = jnp.array([1.0, 0.05, 1.0, 0.05, jnp.log(10.0), jnp.log(10.0), -1.0])
    sd = jnp.array([0.5, 0.05, 0.5, 0.05, 1.0, 1.0, 1.0])

    def rhs(ti, yi, args):
        prey, pred = yi
        alpha, beta, gamma_rate, delta = args
        return jnp.array([alpha * prey - beta * prey * pred, -gamma_rate * pred + delta * prey * pred])

    lv_ode = ODE(rhs=rhs, n_states=2)

    def log_prior(theta):
        rates = jnp.stack((theta["alpha"], theta["beta"], theta["gamma"], theta["delta"]))
        log_inits = jnp.log(jnp.stack((theta["hare0"], theta["lynx0"], theta["sigma"])))
        lp_rates = jsp.stats.norm.logpdf(rates, mean[:4], sd[:4]).sum()
        # Log-normal density on theta > 0 cancels +log(theta) from positive() Jacobian.
        lp_rest = (jsp.stats.norm.logpdf(log_inits, mean[4:], sd[4:]) - log_inits).sum()
        return lp_rates + lp_rest

    def log_lik(theta, data):
        obs_ts, obs_hare, obs_lynx = data
        y0 = jnp.stack((theta["hare0"], theta["lynx0"]))
        args = jnp.stack((theta["alpha"], theta["beta"], theta["gamma"], theta["delta"]))
        ys = solve(lv_ode, y0, obs_ts, args=args, method=method, dt=dt)
        ll_hare = jsp.stats.norm.logpdf(jnp.log(obs_hare), jnp.log(ys[:, 0]), theta["sigma"]).sum()
        ll_lynx = jsp.stats.norm.logpdf(jnp.log(obs_lynx), jnp.log(ys[:, 1]), theta["sigma"]).sum()
        return ll_hare + ll_lynx

    model = Model(
        params=tuple(Param(name, (), positive()) for name in lv_model.PARAMETERS),
        data=(ts, hare, lynx),
        log_prior=log_prior,
        log_lik=log_lik,
    )
    return model.to_target()


@pytest.mark.parametrize("method", ["rk4", "tsit5"])
@pytest.mark.parametrize("unequal", [False, True])
def test_lotka_volterra_model_parity_and_hvp(method, unequal):
    ts_np, hare_np, lynx_np = lv_model.load_data()
    if unequal:
        keep = np.array([0, 1, 3, 6, 8, 12])
        ts_np, hare_np, lynx_np = ts_np[keep], hare_np[keep], lynx_np[keep]
    ts, hare, lynx = map(jnp.asarray, (ts_np, hare_np, lynx_np))
    center = jnp.array([0.0, np.log(0.05), 0.0, np.log(0.05), np.log(10.0), np.log(10.0), -1.0])
    target = build_lv_chmc_target(ts, hare, lynx, method=method, dt=0.05)

    if not unequal:
        ref_logpost, _, ref_center = lv_model.build_model(ode_dt=0.05, ode_solver="tsit5")
        np.testing.assert_allclose(center, ref_center, rtol=0, atol=1e-15)
        if method == "tsit5":
            np.testing.assert_allclose(target.logpdf(center), ref_logpost(center), atol=1e-6)
            np.testing.assert_allclose(
                target.grad(center), jax.grad(ref_logpost)(center), rtol=1e-5, atol=1e-5
            )
        else:
            np.testing.assert_allclose(target.logpdf(center), ref_logpost(center), atol=5e-3)
            np.testing.assert_allclose(
                target.grad(center), jax.grad(ref_logpost)(center), rtol=5e-3, atol=5e-3
            )

    # Verify forward-over-reverse HVP executes without DirectAdjoint errors and matches FD.
    vec = jnp.array([0.3, -0.2, 0.4, 0.1, -0.5, 0.2, 0.6])
    vec = vec / jnp.linalg.norm(vec)
    eps = 1e-5
    actual_hvp = target.hvp(center, vec)
    fd_hvp = (target.grad(center + eps * vec) - target.grad(center - eps * vec)) / (2.0 * eps)
    assert jnp.all(jnp.isfinite(actual_hvp))
    np.testing.assert_allclose(actual_hvp, fd_hvp, rtol=2e-4, atol=2e-4)


def test_metrics_and_sliced_w1_prefix():
    from scipy.stats import wasserstein_distance

    arr = jnp.array([[1.0, 2.0], [3.0, 5.0], [2.0, 1.0], [4.0, 6.0]])
    np.testing.assert_allclose(cov(arr), np.cov(np.asarray(arr), rowvar=False), atol=1e-14)
    np.testing.assert_allclose(cov_diag(arr), jnp.diag(cov(arr)), atol=1e-14)
    mask = jnp.array([True, False, True, True])
    np.testing.assert_allclose(
        masked_cov_diag(arr, mask), np.var(np.asarray(arr)[np.asarray(mask)], axis=0, ddof=1),
        atol=1e-14,
    )
    mat_a = jnp.array([[1.0, 4.0], [0.0, 3.0]])
    mat_b = jnp.array([[2.0, 1.0], [0.0, 3.0]])
    assert float(max_trace_diff(mat_a, mat_b)) == pytest.approx(1.0)
    assert float(max_diff(mat_a, mat_b)) == pytest.approx(3.0)
    assert float(accept_rate(jnp.array([True, False, True, True]))) == pytest.approx(0.75)

    keys = jr.split(jr.key(11), 4)
    xs = jr.normal(keys[0], (120,))
    ys = 0.5 + 1.8 * jr.normal(keys[1], (190,))
    wx = jr.uniform(keys[2], (120,))
    wy = jr.uniform(keys[3], (190,))
    wx, wy = wx / wx.sum(), wy / wy.sum()
    expected = wasserstein_distance(np.asarray(xs), np.asarray(ys), np.asarray(wx), np.asarray(wy))
    np.testing.assert_allclose(w1_1d(xs, ys, wx, wy), expected, atol=1e-13)

    sw1_fn, dirs = build_sw1(3, 25, jr.key(19))
    assert dirs.shape == (25, 3)
    chains = jr.normal(jr.key(23), (3, 40, 3))
    ref = jr.normal(jr.key(29), (80, 3)) + 0.2
    lengths = jnp.array([5, 17, 40])
    prefixed = build_sw1_prefix(sw1_fn)(chains, ref, lengths)
    sliced = jnp.array([sw1_fn(chains[:, :int(num)].reshape(-1, 3), ref) for num in lengths])
    np.testing.assert_allclose(prefixed, sliced, atol=1e-14)


def test_package_isolation_and_public_exports():
    pkg_dir = Path(chmc.__file__).resolve().parent
    assert pkg_dir.name == "chmc" and pkg_dir.parent.name == "src"
    for name in chmc.__all__:
        assert hasattr(chmc, name)
    for entry in pkg_dir.iterdir():
        if entry.name == "__pycache__":
            continue
        assert entry.is_file() and entry.suffix == ".py", f"Unexpected core entry: {entry}"
        source = entry.read_text()
        assert "matplotlib" not in source
        assert "jaxopt" not in source
        assert f"sys.{'path'}" not in source
    own_source = Path(__file__).read_text()
    assert f"sys.{'path'}" not in own_source
    assert "import " + "jaxopt" not in own_source
    assert "from " + "jaxopt" not in own_source
