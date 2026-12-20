"""Focused numerical and experimental-design checks, separate from legacy CHMC tests."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import jax.random as jr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import benchmark_ess as bench
from ess_diagnostics import diagnose, efficiency
from lv_model import build_model, load_data, DEFAULT_DATA
from chmc import (
    PhaseState,
    SeparableSystem,
    Target,
    build_integrator,
    build_kernel,
    config_for,
    init_chain,
)
from chmc.target import gaussian


def test_ess_distinguishes_independence_from_autocorrelation():
    rng = np.random.default_rng(13)
    iid = rng.normal(size=(4, 2000, 2))
    correlated = np.zeros_like(iid)
    correlated[:, 0] = iid[:, 0]
    for i in range(1, iid.shape[1]):
        correlated[:, i] = .9*correlated[:, i-1] + np.sqrt(1-.9**2)*iid[:, i]
    a, b = diagnose(iid), diagnose(correlated)
    assert np.min(a['ess_bulk']) > 5000
    assert np.max(a['rhat']) < 1.01
    assert np.max(b['ess_bulk']) < np.min(a['ess_bulk'])/5
    assert np.all(np.isfinite(b['ess_tail']))


def test_stuck_and_shifted_chains_cannot_win():
    stuck = np.ones((4, 100, 2))
    assert not efficiency(stuck, 1.)['converged']
    rng = np.random.default_rng(17)
    shifted = rng.normal(size=(4, 1000, 2)) + np.arange(4)[:, None, None]*3
    result = efficiency(shifted, 1.)
    assert not result['converged']
    assert np.isnan(result['seconds_per_min_bulk_ess'])
    shifted[0, 0, 0] = np.nan
    assert np.isnan(diagnose(shifted)['ess_bulk'][0])


def test_folded_rhat_detects_scale_disagreement():
    x = np.random.default_rng(8).normal(size=(4, 2000, 1))
    x[0] *= 8
    assert diagnose(x)['rhat'][0] > 1.1


def test_timing_objective_includes_requested_costs():
    x = np.random.default_rng(2).normal(size=(4, 2000, 2))
    r = efficiency(x, 10., 20.)
    assert r['converged']
    assert r['total_seconds_per_min_bulk_ess'] == pytest.approx(3*r['seconds_per_min_bulk_ess'])
    with pytest.raises(ValueError): diagnose(x[0])
    with pytest.raises(ValueError): efficiency(x, 0.)


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_aa_matches_exact_quadratic_avf_step(dtype):
    with jax.enable_x64(dtype == jnp.float64):
        initial = PhaseState(
            jnp.array([0.7, -0.2], dtype=dtype),
            jnp.array([0.3, 0.8], dtype=dtype),
        )
        system = SeparableSystem.from_target(gaussian(dim=2))
        config = config_for('AA', tau=0.1, horizon=0.1, n_steps=1,
                            aa_hist=2, n_pts=2, max_iter=30, tol=1e-6)
        result, info = jax.jit(build_integrator(system, config))(initial)
        assert bool(info.all_converged)
        J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
        init_vec = np.asarray(jnp.concatenate(initial))
        exact = np.linalg.solve(np.eye(4) - 0.05 * J, (np.eye(4) + 0.05 * J) @ init_vec)
        np.testing.assert_allclose(jnp.concatenate(result), exact, atol=2e-6)
        assert abs(float(system.energy(result) - system.energy(initial))) < 2e-6


@pytest.mark.parametrize('method', ['LF', 'AA'])
def test_kernel_uses_distinct_momentum_and_acceptance_keys(method):
    system = SeparableSystem.from_target(gaussian(dim=2))
    config = config_for(method, tau=0.2, horizon=0.2, n_steps=1,
                        aa_hist=2, n_pts=2, max_iter=20, tol=1e-5)
    initial = init_chain(system, jnp.array([0.5, -0.1], dtype=jnp.float32))
    key = jr.key(12)
    ak, pk = jr.split(key)
    start = PhaseState(initial.state.pos, jr.normal(pk, initial.state.pos.shape, dtype=jnp.float32))
    proposed, _ = build_integrator(system, config)(start)
    delta_h = system.energy(proposed) - system.energy(start)
    accept = bool(jnp.log(jr.uniform(ak, dtype=jnp.float32)) <= jnp.minimum(0.0, -delta_h))
    carry, record = jax.jit(build_kernel(system, config))(initial, key)
    assert bool(record.accepted) == accept and bool(record.finite)
    np.testing.assert_allclose(record.delta_h, delta_h, atol=1e-6)
    expected = proposed if accept else start
    np.testing.assert_allclose(carry.state.pos, expected.pos, atol=1e-6)
    np.testing.assert_allclose(carry.state.mom, expected.mom, atol=1e-6)


def test_nonfinite_proposal_is_rejected():
    target = Target(1, lambda pos: jnp.where(jnp.all(jnp.abs(pos) < 1), -0.5 * jnp.sum(pos**2), jnp.nan))
    system = SeparableSystem.from_target(target)
    initial = init_chain(system, jnp.array([0.5], dtype=jnp.float32))
    config = config_for('LF', tau=10.0, horizon=10.0, n_steps=1)
    carry, record = jax.jit(build_kernel(system, config))(initial, jr.key(1))
    assert not bool(record.accepted) and not bool(record.finite)
    np.testing.assert_array_equal(carry.state.pos, initial.state.pos)


def test_grid_preserves_actual_T_equals_N_tau():
    args = bench.parser().parse_args(['--times','.25','--taus','.04'])
    grid = bench.configurations(args)
    for s in grid:
        assert s['T']==s['N']*s['tau'] and s['N']>=1
        assert s['requested_T']==.25
    assert {s['method'] for s in grid}=={'HMC','AA'}


def test_gaussian_end_to_end_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'build_model', lambda *a: (lambda x:-.5*jnp.sum(x*x), None,jnp.zeros(7)))
    args = bench.parser().parse_args(['--preset','smoke','--output',str(tmp_path),'--chains','2','--draws','8'])
    args.warmup=0
    bench.run(args)
    results = list(tmp_path.glob('*/result.json'))
    assert len(results)==2
    assert all(json.loads(p.read_text())['eligible'] is False for p in results)
    assert json.loads((tmp_path/'comparison.json').read_text())['AA_speedup_over_HMC'] is None
    mtimes = [p.stat().st_mtime_ns for p in results]
    bench.run(args)
    assert mtimes==[p.stat().st_mtime_ns for p in results]
    args.ode_dt=.01
    with pytest.raises(ValueError, match='manifest differs'): bench.run(args)


def test_short_unconverged_results_are_not_ranked(tmp_path):
    for method in ('AA','HMC'):
        directory = tmp_path/method; directory.mkdir()
        bench.atomic_json(directory/'result.json', dict(configuration={'method':method},
                          eligible=False, seconds_per_min_bulk_ess=.001, diagnostics={}))
    assert bench.summarize(tmp_path)['best']=={}


def test_data_and_model_gradient_against_finite_differences():
    ts, hare, lynx = load_data()
    assert len(ts)==21 and ts[0]==0 and ts[-1]==20
    with jax.enable_x64(True):
        posterior, predict, center = build_model(ode_dt=.02)
        fn, derivative = jax.jit(posterior), jax.jit(jax.grad(posterior))
        value, gradient = jax.block_until_ready((fn(center), derivative(center)))
        assert np.isfinite(value) and np.all(np.isfinite(gradient))
        # Two directions exercise dynamics and likelihood scale independently.
        for index in (0,6):
            direction = jnp.eye(7)[index]; h=1e-5
            difference = float((fn(center+h*direction)-fn(center-h*direction))/(2*h))
            assert float(gradient[index]) == pytest.approx(difference, rel=2e-4, abs=2e-3)
        prey, predator = predict(center)
        assert np.all(np.asarray(prey)>0) and np.all(np.asarray(predator)>0)


def test_ode_refinement_at_initial_center():
    with jax.enable_x64(True):
        coarse, _, center = build_model(ode_dt=.02)
        fine, _, _ = build_model(ode_dt=.01)
        assert abs(float(jax.jit(coarse)(center)-jax.jit(fine)(center))) < .02


def test_verlet_matches_tsit5_with_second_order_convergence():
    with jax.enable_x64(True):
        reference, _, center = build_model(ode_dt=.005)
        ref = float(jax.jit(reference)(center))
        errors = []
        for dt in (.1, .05):
            verlet, predict, _ = build_model(ode_dt=dt, ode_solver='verlet')
            errors.append(abs(float(jax.jit(verlet)(center)) - ref))
        assert errors[1] < .02
        assert 3 < errors[0]/errors[1] < 5   # halving h cuts the error ~4x
        prey, predator = predict(center)
        assert prey.shape == predator.shape == (21,)


def test_verlet_gradient_against_finite_differences():
    with jax.enable_x64(True):
        posterior, _, center = build_model(ode_dt=.05, ode_solver='verlet')
        fn, derivative = jax.jit(posterior), jax.jit(jax.grad(posterior))
        gradient = derivative(center)
        for index in range(7):
            direction = jnp.eye(7)[index]; h = 1e-5
            difference = float((fn(center+h*direction)-fn(center-h*direction))/(2*h))
            assert float(gradient[index]) == pytest.approx(difference, rel=2e-4, abs=2e-3)


def test_comparison_reports_correct_speedup_and_repeats(tmp_path):
    for method, seconds in [('HMC', .4), ('AA', .2)]:
        directory = tmp_path/method; directory.mkdir()
        bench.atomic_json(directory/'result.json', dict(configuration={'method':method},
            eligible=True, seconds_per_min_bulk_ess=seconds,
            diagnostics={'per_repeat':[{'seconds_per_min_bulk_ess':seconds}]}))
    result = bench.summarize(tmp_path)
    assert result['AA_speedup_over_HMC'] == pytest.approx(2.)
    assert result['paired_repeat_speedups'] == [2.]
