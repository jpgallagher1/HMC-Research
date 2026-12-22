"""
Description:
    Tests for the v3 chmc package: derivative oracles for every target, AVF solvers
    and Schur determinants, golden fixtures for leapfrog, HMC and CHMC, sampler
    guards, the ODE and model layers, and metrics.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-12-19
Last Modified: 2026-12-19
Version: 0.3.0
"""

from math import gamma
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np
import pytest

import chmc
from chmc.datatypes import QP, IntegratorConfig, build_configs, config_for
from chmc.hamiltonian import Hamiltonian, dense_mass, diag_mass, identity_mass
from chmc.integrator import avf_jac, avf_logdet, avf_step, build_integrator, gauss_legendre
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
from chmc.solver import Iterate, anderson, fpi, newton
from chmc.target import Target, banana, fill_derivatives, funnel, gaussian, gmm, max_tau
from chmc.target import p_chi, p_gauss, tridiag_prec
from scripts.lotka_volterra import lv_model

jax.config.update("jax_enable_x64", True)
data_dir = Path(__file__).with_name("data")


def target_oracle(family):
    """A target, an interior point qq, and an independent formula for log π."""
    qq = jnp.array([0.65, -0.8])
    if family == "gaussian":
        prec = jnp.array([[2.1, -0.4], [-0.4, 1.3]])
        return gaussian(prec=prec), qq, lambda xx: -0.5 * xx @ prec @ xx
    if family == "p_gauss":
        return p_gauss(2, 3.5), qq, lambda xx: -jnp.linalg.norm(xx, ord=3.5)**3.5 / 3.5
    if family == "p_chi":
        return p_chi(7, 4), qq[:1], lambda xx: 6 * jnp.log(xx[0]) - xx[0]**4 / 4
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

        return gmm(weights, locs, scales), qq, mixture_reference

    def banana_reference(xx):
        offset = xx[0] + 0.7
        center = 0.3 - 1.05 * offset + offset**2
        return -offset**2 - (xx[1] - center)**2

    return banana(x0=-0.7, y0=0.3, rho=0.25), qq, banana_reference


@pytest.mark.parametrize("family", ["gaussian", "p_gauss", "p_chi", "funnel", "gmm", "banana"])
def test_target_derivatives_and_diagonal_structure(family):
    target, qq, reference = target_oracle(family)
    target = fill_derivatives(target)
    vv = jnp.linspace(-0.6, 0.8, qq.size)
    expected_grad = jax.grad(reference)(qq)
    expected_hess = jax.hessian(reference)(qq)
    shifted = qq + 0.1
    np.testing.assert_allclose(
        target.logpdf(shifted) - target.logpdf(qq), reference(shifted) - reference(qq),
        atol=2e-14,
    )
    np.testing.assert_allclose(target.grad(qq), expected_grad, atol=3e-14)
    np.testing.assert_allclose(target.hvp(qq, vv), expected_hess @ vv, atol=5e-14)
    if family in ("p_gauss", "p_chi", "gmm"):
        np.testing.assert_allclose(jnp.diag(target.diag_hess(qq)), expected_hess, atol=4e-14)
    else:
        assert target.diag_hess is None


def test_gaussian_representations_and_stability_limit():
    prec = tridiag_prec(3, 0.25)
    expected = np.array([[1, 0.25, 0], [0.25, 1, 0.25], [0, 0.25, 1]])
    np.testing.assert_array_equal(prec, expected)
    assert float(max_tau(prec)) == pytest.approx(2 / np.sqrt(np.linalg.eigvalsh(expected)[-1]))
    qq = jnp.array([-0.3, 0.5, 1.1])
    for target in (gaussian(prec=prec), gaussian(cov=jnp.linalg.inv(prec)),
                   gaussian(dim=3, prec_dot=lambda vv: prec @ vv)):
        np.testing.assert_allclose(target.grad(qq), -expected @ qq, atol=1e-14)
    np.testing.assert_array_equal(gaussian(dim=3).diag_hess(qq), -np.ones(3))
    np.testing.assert_allclose(gaussian(cov=jnp.array([1.0, 2.0, 0.5])).diag_hess(qq),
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
    qp = QP(jnp.ones((2, 3)), jnp.zeros((2, 3)))
    assert qp.dim == 3 and len(jax.tree.leaves(qp)) == 2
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
    vv = jnp.array([-1.1, 0.4])
    np.testing.assert_allclose(mass.dot(vv), matrix @ vv, atol=2e-15)
    np.testing.assert_allclose(mass.inv_dot(vv), np.linalg.solve(matrix, vv), atol=3e-15)
    root = jax.vmap(mass.sqrt_dot)(jnp.eye(vv.size)).T
    np.testing.assert_allclose(root @ root.T, matrix, atol=3e-15)
    HH = Hamiltonian.from_target(gaussian(dim=2), mass)
    qp = QP(jnp.array([0.5, -1.3]), vv)
    expected = 0.5 * (qp.qq @ qp.qq + vv @ np.linalg.solve(matrix, vv))
    np.testing.assert_allclose(HH(qp), expected, atol=3e-15)


def quartic_force(left, right):
    """
    ḡ for U = Σ q⁴/4, per coordinate, exact for equal endpoints too:
        ∫₀¹ ((1 - t) q0 + t q1)³ dt = (q0 + q1)(q0² + q1²)/4
    """
    return 0.25 * (left + right) * (left**2 + right**2)


def quartic_fixture():
    return QP(jnp.array([0.7, -0.4, 1.2]), jnp.array([0.3, 0.6, -0.1]))


def one_step_config(method, tau=0.25, **options):
    defaults = dict(tol=2e-13, max_iter=100, aa_hist=3, lin_tol=1e-14, n_pts=3)
    defaults.update(options)
    return config_for(method, tau=tau, horizon=tau, n_steps=1, **defaults)


def test_standalone_anderson_matches_frozen_quartic_fixed_point():
    qp0, tau = quartic_fixture(), 0.25
    qq_drift = qp0.qq + tau * qp0.pp

    def GG(qq1):
        return qq_drift - 0.5 * tau**2 * quartic_force(qp0.qq, qq1)

    def at(qq1):
        G_qq1 = GG(qq1)
        return Iterate(qq1, G_qq1, None, jnp.linalg.norm(G_qq1 - qq1))

    last, info = anderson(at, qq_drift, aa_hist=3, aa_beta=1.0, tol=1e-14, max_iter=100)
    assert info.converged and info.n_iter > 0
    np.testing.assert_allclose(last.xx, np.load(data_dir / "aa_jaxopt_step.npy"),
                               rtol=0, atol=2e-14)
    assert float(info.resid_norm) == pytest.approx(float(jnp.linalg.norm(GG(last.xx) - last.xx)),
                                                   abs=2e-16)


@pytest.mark.parametrize("method", ["FPI", "AA", "Newton", "NewtonGMRES", "NewtonDense"])
def test_all_solvers_against_quartic_phase_step_and_energy_defect(method):
    qp0 = quartic_fixture()
    HH = Hamiltonian.from_target(p_gauss(3, 4))
    config = one_step_config(method)
    qp1, info = build_integrator(HH, config)(qp0)
    expected = np.load(data_dir / "aa_jaxopt_step.npy")
    np.testing.assert_allclose(qp1.qq, expected, rtol=0, atol=4e-13)
    expected_pp = qp0.pp - config.tau * quartic_force(qp0.qq, expected)
    np.testing.assert_allclose(qp1.pp, expected_pp, rtol=0, atol=4e-13)
    assert info.all_converged and 0 < info.total_iters <= config.max_iter
    gbar = quartic_force(qp0.qq, qp1.qq)
    defect = qp1.qq - qp0.qq - config.tau * (qp0.pp + qp1.pp) / 2
    assert float(info.max_resid) == pytest.approx(float(jnp.linalg.norm(defect)), abs=4e-16)
    delta_H = HH(qp1) - HH(qp0)
    assert float(delta_H) == pytest.approx(float(gbar @ defect), abs=1e-15)
    assert abs(delta_H) <= jnp.linalg.norm(gbar) * config.tol + 1e-15


@pytest.mark.parametrize("method", ["fpi", "aa", "newton_cg", "newton_gmres", "newton_dense"])
def test_terminal_residual_at_zero_or_capped_updates(method):
    def GG(xx):
        return 0.4 * jnp.sin(xx)

    def RR(xx):
        return xx - GG(xx)

    def at(xx):
        return Iterate(xx, GG(xx), RR(xx), jnp.linalg.norm(RR(xx)))

    def jac_at(xx):
        return lambda vv: (1 - 0.4 * jnp.cos(xx)) * vv

    def run(xx0):
        if method == "fpi":
            return fpi(at, xx0, tol=1e-14, max_iter=1)
        if method == "aa":
            return anderson(at, xx0, aa_hist=2, aa_beta=0.7, tol=1e-14, max_iter=1)
        return newton(at, jac_at, xx0, tol=1e-14, max_iter=1,
                      linsolve=method.removeprefix("newton_"))

    for xx0, expected_iters, converged in ((0.0, 0, True), (0.8, 1, False)):
        last, info = run(jnp.array([xx0]))
        assert int(info.n_iter) == expected_iters and bool(info.converged) == converged
        assert float(info.resid_norm) == pytest.approx(float(jnp.linalg.norm(RR(last.xx))),
                                                       abs=3e-16)
    _, info = run(jnp.array([jnp.nan]))
    assert not info.converged and not jnp.isfinite(info.resid_norm)


def test_one_linear_cg_iteration_gives_exact_jacobi_newton_correction():
    qq0, pp0 = jnp.array([-1.8, 0.55, 2.4]), jnp.array([-0.14, 0.72, 0.55])
    diagonal, tau = jnp.array([0.8, 3.4, 1.7]), 0.65
    qq_drift = qq0 + tau * pp0 / diagonal
    gbar = quartic_force(qq0, qq_drift)
    hess1 = (qq0**2 + 2 * qq0 * qq_drift + 3 * qq_drift**2) / 4
    expected = qq_drift - (0.5 * tau**2 * gbar) / (diagonal + 0.5 * tau**2 * hess1)
    HH = Hamiltonian.from_target(p_gauss(3, 4), diag_mass(diagonal))
    config = one_step_config("Newton", tau, max_iter=1, lin_max_iter=1, residual_norm="position")
    qp1, info = build_integrator(HH, config)(QP(qq0, pp0))
    assert int(info.total_iters) == 1
    np.testing.assert_allclose(qp1.qq, expected, rtol=0, atol=8e-15)


def schur_case(family):
    """A diagonal problem, or a dense non-commuting mass with the funnel's arrow Hessian."""
    if family == "p_gauss":
        mass = diag_mass(jnp.array([1.3, 0.6, 1.7]))
        target = p_gauss(3, 4)
    else:
        mass = dense_mass(jnp.array([[1.3, 0.2, -0.1], [0.2, 0.9, 0.15], [-0.1, 0.15, 1.7]]))
        target = funnel(3, 1.7)
    qp0 = QP(jnp.array([0.55, -0.75, 1.1]), jnp.array([0.6, 0.8, -0.35]))
    return Hamiltonian.from_target(target, mass), mass, qp0


@pytest.mark.parametrize("family", ["p_gauss", "funnel"])
def test_schur_operators_against_position_jacobians(family):
    HH, mass, qp0 = schur_case(family)
    tau = 0.4
    qq0, qq1 = qp0.qq, jnp.array([0.72, -0.41, 0.93])
    vv = jnp.array([0.5, -0.25, 0.9])
    ti, wi = gauss_legendre(3)
    ref_ti, ref_wi = np.polynomial.legendre.leggauss(3)
    ref_ti = jnp.asarray((ref_ti + 1) / 2)
    ref_wi = jnp.asarray(ref_wi / 2)

    def gbar(left, right):
        QQ = (1 - ref_ti[:, None]) * left + ref_ti[:, None] * right
        return ref_wi @ jax.vmap(jax.grad(HH.UU))(QQ)

    def RR(right):
        return mass.dot(right - qq0) - tau * qp0.pp + 0.5 * tau**2 * gbar(qq0, right)

    def q0_factor(left):
        return mass.dot(left) + 0.5 * tau**2 * gbar(left, qq1)

    for ci, jacobian in ((ti, jax.jacfwd(RR)(qq1)), (1 - ti, jax.jacfwd(q0_factor)(qq0))):
        matvec = avf_jac(HH, tau, qq0, qq1, ti, wi * ci)
        np.testing.assert_allclose(matvec(vv), jacobian @ vv, rtol=0, atol=2e-14)
        np.testing.assert_allclose(jacobian, jacobian.T, rtol=0, atol=2e-15)


@pytest.mark.parametrize("family,n_pts", [("p_gauss", 3), ("funnel", 3), ("funnel", 1)])
def test_schur_logdet_against_full_phase_derivative(family, n_pts):
    HH, _, qp0 = schur_case(family)
    config = one_step_config("NewtonDense", 0.4, n_pts=n_pts, tol=8e-16,
                             residual_norm="position")
    ti, wi = gauss_legendre(n_pts)

    def step(qp):
        return avf_step(HH, qp, config.tau, config)

    def flat_step(values):
        qq, pp = jnp.split(values, 2)
        qp1, _, _, _ = step(QP(qq, pp))
        return jnp.concatenate(qp1)

    qp1, info, _, _ = step(qp0)
    assert info.converged
    jacobian = jax.jacfwd(flat_step)(jnp.concatenate(qp0))
    expected_sign, expected_logdet = np.linalg.slogdet(np.asarray(jacobian))
    logdet, sign = avf_logdet(HH, config.tau, qp0.qq, qp1.qq, ti, wi)
    assert float(sign) == expected_sign
    assert float(logdet) == pytest.approx(expected_logdet, abs=2e-14)
    if n_pts == 1:
        assert float(logdet) == 0.0
    else:
        assert abs(expected_logdet) > 1e-5


@pytest.mark.parametrize("diagonal", [True, False])
def test_orientation_reversing_schur_factors(diagonal):
    # U = (q² - 1)² on [0, 1] gives H0 = -1 and H1 = +1. At τ = 2 the ratio is -1/3.
    def diag_hess(qq):
        return 4 - 12 * qq**2

    target = Target(1, lambda qq: -(qq[0]**2 - 1)**2,
                    diag_hess=diag_hess if diagonal else None)
    HH = Hamiltonian.from_target(target)
    ti, wi = gauss_legendre(3)
    logdet, sign = avf_logdet(HH, 2.0, jnp.zeros(1), jnp.ones(1), ti, wi)
    assert float(sign) == -1.0
    assert float(logdet) == pytest.approx(-np.log(3.0), abs=5e-15)


def test_midpoint_shortcut_describes_implicit_map_at_an_early_exit():
    # At the origin the predictor already solves the primal equation. Its local,
    # zero-update branch has a different Jacobian from the implicit midpoint map.
    tau = 0.6
    config = one_step_config("FPI", tau, n_pts=1, logdet=True)
    integrate = build_integrator(Hamiltonian.from_target(gaussian(dim=1)), config)

    def flat_step(xx):
        return jnp.concatenate(integrate(QP(xx[:1], xx[1:]))[0])

    zeros = jnp.zeros(1)
    _, info = integrate(QP(zeros, zeros))
    assert info.all_converged and int(info.total_iters) == 0 and float(info.logdet) == 0
    jacobian = jax.jacfwd(flat_step)(jnp.zeros(2))
    assert np.linalg.det(np.asarray(jacobian)) == pytest.approx(1 + tau**2 / 2, abs=3e-15)


def test_debug_trajectory_aggregates_and_reverses():
    HH = Hamiltonian.from_target(p_gauss(3, 4))
    qp0 = quartic_fixture()
    config = config_for("NewtonDense", tau=0.2, horizon=0.8, n_steps=4,
                        tol=1e-14, max_iter=12, n_pts=3, logdet=True)
    integrate = build_integrator(HH, config)
    qp_end, summary = integrate(qp0)
    debug_end, detail = build_integrator(HH, config._replace(debug=True))(qp0)
    assert detail.traj.qq.shape == detail.traj.pp.shape == (4, 3)
    np.testing.assert_allclose(debug_end, qp_end, atol=2e-14)
    np.testing.assert_allclose(detail.traj.qq[-1], qp_end.qq, atol=2e-14)
    assert int(summary.total_iters) == int(detail.step_info.n_iter.sum())
    assert bool(summary.all_converged) == bool(detail.step_info.converged.all())
    assert float(summary.max_resid) == pytest.approx(float(detail.step_info.resid_norm.max()))
    np.testing.assert_allclose([summary.logdet, detail.logdet], detail.step_logdets.sum(),
                               rtol=0, atol=2e-15)
    np.testing.assert_array_equal(detail.step_signs, np.ones(config.n_steps))
    restored, reverse_info = integrate(qp_end, tau=-config.tau)
    np.testing.assert_allclose(restored, qp0, rtol=0, atol=5e-14)
    assert float(summary.logdet + reverse_info.logdet) == pytest.approx(0.0, abs=2e-14)


def test_dynamic_time_step_count_and_mass_reuse_one_jit_trace():
    HH = Hamiltonian.from_target(gaussian(dim=2))
    integrate = build_integrator(HH, one_step_config("LF"))
    qp0 = QP(jnp.array([0.3, -0.8]), jnp.array([1.2, 0.4]))
    traces = []

    @jax.jit
    def advance(tau, steps, mass):
        traces.append(None)
        return integrate(qp0, tau=tau, n_steps=steps, mass=mass)[0]

    for tau, steps, diagonal in ((0.1, 2, [2.0, 0.8]), (0.24, 3, [1.1, 1.3])):
        qp_end = advance(jnp.asarray(tau), jnp.int32(steps), diag_mass(jnp.array(diagonal)))
        qq, pp = map(np.asarray, qp0)
        for _ in range(steps):
            qq_half = qq + 0.5 * tau * pp / diagonal
            pp = pp - tau * qq_half
            qq = qq_half + 0.5 * tau * pp / diagonal
        np.testing.assert_allclose(qp_end, (qq, pp), atol=3e-15)
    assert len(traces) == 1


@pytest.mark.parametrize("integrator,solver", [("leapfrog", "aa"), ("avf", None),
                                                ("avf", "unknown"), ("unknown", None)])
def test_integrator_rejects_invalid_dispatch(integrator, solver):
    config = IntegratorConfig(0.1, 0.1, 1, integrator=integrator, solver=solver)
    with pytest.raises(ValueError):
        build_integrator(Hamiltonian.from_target(gaussian(dim=1)), config)


def test_leapfrog_and_hmc_frozen_positions_with_independent_keys():
    tau, steps = 0.2, 5
    cov_mat = np.array([[1.0, 1 / 3], [1 / 3, 1.0]])
    prec = np.linalg.inv(cov_mat)
    HH = Hamiltonian.from_target(gaussian(cov=jnp.asarray(cov_mat)))
    config = config_for("LF", tau=tau, horizon=tau * steps, n_steps=steps)
    initial_key, chain_key, _ = jr.split(jr.key(1), 3)
    qp0 = QP(*jnp.split(jr.normal(initial_key, (4,)), 2))
    qp_end, _ = build_integrator(HH, config)(qp0)
    np.testing.assert_allclose(jnp.concatenate(qp_end), np.load(data_dir / "lf_traj.npy"),
                               rtol=0, atol=2e-15)

    keys = jr.split(chain_key, 4)
    records = sample(HH, config, qp0, keys)
    np.testing.assert_allclose(extract_positions(records), np.load(data_dir / "hmc_samples.npy"),
                               rtol=0, atol=3e-15)
    qq = np.asarray(qp0.qq)
    for idx, key in enumerate(keys):
        key_accept, key_draw = jr.split(key)
        pp = np.asarray(jr.normal(key_draw, qq.shape))
        H0 = 0.5 * (qq @ prec @ qq + pp @ pp)
        qq_star = qq.copy()
        for _ in range(steps):
            qq_half = qq_star + tau * pp / 2
            pp = pp - tau * (prec @ qq_half)
            qq_star = qq_half + tau * pp / 2
        delta_H = 0.5 * (qq_star @ prec @ qq_star + pp @ pp) - H0
        accepted = np.log(float(jr.uniform(key_accept))) <= min(0.0, -delta_H)
        assert bool(records.accepted[idx]) == accepted and bool(records.finite[idx])
        assert float(extract_energy(records)[idx]) == pytest.approx(delta_H, abs=3e-15)
        if accepted:
            qq = qq_star
            np.testing.assert_allclose(extract_momenta(records)[idx], pp, atol=3e-15)
        np.testing.assert_allclose(records.qp.qq[idx], qq, atol=3e-15)


def test_one_initial_and_one_proposed_potential_evaluation_per_transition():
    evaluations = []

    def logpdf(qq):
        jax.debug.callback(lambda values: evaluations.append(np.asarray(values)), qq, ordered=True)
        return -0.5 * qq @ qq

    target = Target(2, logpdf, grad=lambda qq: -qq)
    HH = Hamiltonian.from_target(target)
    config = one_step_config("LF")
    qq0 = jnp.array([0.8, -0.3])
    keys = jr.split(jr.key(42), 3)
    records = jax.jit(lambda consumed: sample(HH, config, qq0, consumed))(keys)
    jax.block_until_ready(records)
    jax.effects_barrier()
    assert len(evaluations) == 1 + len(keys)
    np.testing.assert_array_equal(evaluations[0], qq0)


@pytest.mark.parametrize("failure", ["force", "potential", "logdet"])
def test_nonfinite_proposal_preserves_position_and_potential(failure):
    def logpdf(qq):
        if failure == "potential":
            return jnp.where(qq[0] == 0.0, 0.0, -jnp.inf)
        return -0.5 * qq @ qq

    def grad(qq):
        return jnp.full_like(qq, jnp.nan) if failure == "force" else -qq

    def diag_hess(qq):
        return jnp.full_like(qq, jnp.nan)

    target = Target(1, logpdf, grad=grad, diag_hess=diag_hess)
    method = "FPI" if failure == "logdet" else "LF"
    config = one_step_config(method, logdet=failure == "logdet")
    HH = Hamiltonian.from_target(target)
    state0 = init_chain(HH, jnp.zeros(1))
    key = jr.key(3)
    state1, record = build_kernel(HH, config)(state0, key)
    assert not record.finite and not record.accepted
    np.testing.assert_array_equal(state1.qp.qq, state0.qp.qq)
    np.testing.assert_array_equal(state1.U0, state0.U0)
    np.testing.assert_array_equal(state1.qp.pp, jr.normal(jr.split(key)[1], (1,)))
    if failure == "logdet":
        assert jnp.isfinite(record.delta_H) and not jnp.isfinite(record.logdet)


def test_default_rejects_unconverged_and_opt_out_uses_metropolis():
    # A constant force gives a known finite energy defect τ²/2 at the drift predictor.
    target = Target(1, lambda qq: -qq[0], grad=lambda qq: -jnp.ones_like(qq))
    HH = Hamiltonian.from_target(target)
    state0 = init_chain(HH, jnp.array([0.7]))
    key = jr.key(7)
    config = one_step_config("FPI", 0.1, max_iter=0)
    assert float(jr.uniform(jr.split(key)[0])) < np.exp(-0.5 * config.tau**2)
    for reject in (True, False):
        configured = config if reject else config._replace(reject_unconverged=False)
        state1, record = build_kernel(HH, configured)(state0, key)
        assert record.finite and not record.all_converged and bool(record.accepted) != reject
        assert float(record.delta_H) == pytest.approx(0.5 * config.tau**2, abs=2e-15)
        assert float(state1.U0) == pytest.approx(float(state1.qp.qq[0]))


def test_midpoint_and_chmc_frozen_fixtures_and_analytic_linear_system():
    tau, steps = 0.2, 5
    cov_mat = np.array([[1.0, 1 / 3], [1 / 3, 1.0]])
    HH = Hamiltonian.from_target(gaussian(cov=jnp.asarray(cov_mat)))
    config = config_for(
        "NewtonDense", tau=tau, horizon=tau * steps, n_steps=steps,
        n_pts=1, tol=1e-2, max_iter=2,
    )
    initial_key, _, chmc_key = jr.split(jr.key(1), 3)
    qp0 = QP(*jnp.split(jr.normal(initial_key, (4,)), 2))
    qp_end, info = build_integrator(HH, config)(qp0)
    assert info.all_converged
    np.testing.assert_allclose(
        jnp.concatenate(qp_end), np.load(data_dir / "midptNewton_traj.npy"), rtol=0, atol=2e-15
    )

    records = sample(
        HH, config._replace(tol=1e-12), qp0, jr.split(chmc_key, 4)
    )
    np.testing.assert_allclose(
        extract_positions(records), np.load(data_dir / "chmc_samples.npy"), rtol=0, atol=3e-15
    )
    assert extract_positions(records, accepted_only=True).shape[1] == 2
    assert extract_momenta(records, accepted_only=True).shape[1] == 2
    assert extract_energy(records, accepted_only=True).shape == (int(jnp.sum(records.accepted)),)

    # Analytic linear ODE from the legacy suite (scipy.linalg.expm reference).
    exact_qq = np.array([0.53286718, 0.82045343])
    exact_pp = np.array([-0.86215084, 0.50585114])
    oscillator = Hamiltonian.from_target(gaussian(prec=tridiag_prec(2, 0.05)))
    qp_start = QP(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
    for method, extra in (("LF", {}), ("NewtonDense", dict(n_pts=1, tol=1e-10, max_iter=10))):
        cfg = config_for(method, tau=0.1, horizon=1.0, n_steps=10, **extra)
        qp_end, _ = build_integrator(oscillator, cfg)(qp_start)
        np.testing.assert_allclose(qp_end.qq, exact_qq, atol=5e-3)
        np.testing.assert_allclose(qp_end.pp, exact_pp, atol=5e-3)


@pytest.mark.parametrize("kind", ["diagonal", "dense"])
def test_nonidentity_mass_requires_explicit_residual_norm(kind):
    mass = diag_mass(jnp.array([2.0, 0.5])) if kind == "diagonal" else dense_mass(
        jnp.array([[2.0, 0.2], [0.2, 0.8]])
    )
    HH = Hamiltonian.from_target(p_gauss(2, 4), mass)
    qp0 = QP(jnp.array([0.3, -0.4]), jnp.array([0.2, 0.5]))
    with pytest.raises(ValueError, match="residual_norm"):
        build_integrator(HH, one_step_config("NewtonDense"))(qp0)
    for norm in ("position", "scaled", "mass"):
        cfg = one_step_config("NewtonDense", residual_norm=norm)
        qp1, info = build_integrator(HH, cfg)(qp0)
        assert info.all_converged and jnp.all(jnp.isfinite(qp1.qq))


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

    ode = ODE(rhs=rhs, n_states=2)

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
        ys = solve(ode, y0, ts, args=params, method=method, dt=0.05)
        return jnp.sum(ys**2 * jnp.array([1.0, 0.5]))

    def ref_objective(params):
        ys = analytic(params)
        return jnp.sum(ys**2 * jnp.array([1.0, 0.5]))

    params = jnp.array([0.9, 0.3])
    vv = jnp.array([0.6, -0.7])
    tol = 1e-6 if method == "rk4" else 1e-5
    np.testing.assert_allclose(objective(params), ref_objective(params), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        jax.grad(objective)(params), jax.grad(ref_objective)(params), rtol=tol, atol=tol
    )
    actual_hvp = jax.jvp(jax.grad(objective), (params,), (vv,))[1]
    ref_hvp = jax.jvp(jax.grad(ref_objective), (params,), (vv,))[1]
    np.testing.assert_allclose(actual_hvp, ref_hvp, rtol=5 * tol, atol=5 * tol)


def test_rk4_fourth_order_convergence():
    ts = jnp.array([0.0, 1.0, 2.0])
    y0 = jnp.array([1.0])
    ode = ODE(rhs=lambda ti, yi, args: args * yi, n_states=1)
    rate = jnp.array(-1.3)
    exact = jnp.exp(rate * ts)[:, None]
    err_coarse = float(jnp.max(jnp.abs(solve(ode, y0, ts, rate, "rk4", dt=0.1) - exact)))
    err_fine = float(jnp.max(jnp.abs(solve(ode, y0, ts, rate, "rk4", dt=0.05) - exact)))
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

    # Forward-over-reverse HVP runs without DirectAdjoint errors and matches finite differences.
    vv = jnp.array([0.3, -0.2, 0.4, 0.1, -0.5, 0.2, 0.6])
    vv = vv / jnp.linalg.norm(vv)
    eps = 1e-5
    actual_hvp = target.hvp(center, vv)
    fd_hvp = (target.grad(center + eps * vv) - target.grad(center - eps * vv)) / (2.0 * eps)
    assert jnp.all(jnp.isfinite(actual_hvp))
    np.testing.assert_allclose(actual_hvp, fd_hvp, rtol=2e-4, atol=2e-4)


def test_metrics_and_sliced_w1_prefix():
    from scipy.stats import wasserstein_distance

    XX = jnp.array([[1.0, 2.0], [3.0, 5.0], [2.0, 1.0], [4.0, 6.0]])
    np.testing.assert_allclose(cov(XX), np.cov(np.asarray(XX), rowvar=False), atol=1e-14)
    np.testing.assert_allclose(cov_diag(XX), jnp.diag(cov(XX)), atol=1e-14)
    mask = jnp.array([True, False, True, True])
    np.testing.assert_allclose(
        masked_cov_diag(XX, mask), np.var(np.asarray(XX)[np.asarray(mask)], axis=0, ddof=1),
        atol=1e-14,
    )
    AA = jnp.array([[1.0, 4.0], [0.0, 3.0]])
    BB = jnp.array([[2.0, 1.0], [0.0, 3.0]])
    assert float(max_trace_diff(AA, BB)) == pytest.approx(1.0)
    assert float(max_diff(AA, BB)) == pytest.approx(3.0)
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
