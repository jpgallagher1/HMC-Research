"""Standalone Hudson Bay posterior; does not execute notebook cells."""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from diffrax import diffeqsolve, ODETerm, SaveAt, Tsit5

PARAMETERS = ('alpha', 'beta', 'gamma', 'delta', 'hare0', 'lynx0', 'sigma')
DEFAULT_DATA = Path(__file__).resolve().parents[2] / 'data' / 'hudson-bay-lynx-hare.csv'


def load_data(path=DEFAULT_DATA):
    data = np.loadtxt(path, delimiter=',', skiprows=3)
    if data.ndim != 2 or data.shape[1] != 3 or not np.all(np.isfinite(data)):
        raise ValueError('Expected finite year, lynx, hare columns')
    if np.any(data[:, 1:] <= 0) or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('Observation counts must be positive and years increasing')
    return data[:, 0] - data[0, 0], data[:, 2], data[:, 1]


def gen_verlet_log_solve(n_obs, obs_dt, ode_dt):
    """Stormer-Verlet (Strang splitting) for Lotka-Volterra in log coordinates.

    With u = log(prey), v = log(predator) the system
        du/dt = alpha - beta e^v,   dv/dt = delta e^u - gamma
    is Hamiltonian, H(u, v) = delta e^u - gamma u + beta e^v - alpha v, and
    separable: each half-flow (u with v frozen, v with u frozen) is exact.
    The half-u / full-v / half-u composition is symplectic, second order and
    time reversible, so it keeps the LV invariant H to O(h^2) with no drift.

    Observations must be equally spaced (obs_dt apart). Each interval is split
    into n_sub = ceil(obs_dt / ode_dt) equal steps, so the effective step is
    h = obs_dt / n_sub <= ode_dt. Returns solve(args, u0, v0) -> (u, v), each of
    shape (n_obs,), with the initial state as the first entry.
    """
    n_sub = max(1, int(np.ceil(obs_dt / ode_dt - 1e-9)))
    h = obs_dt / n_sub

    def solve(args, u0, v0):
        a, b, g, d = args

        def step(_, uv):
            u, v = uv
            u = u + .5*h*(a - b*jnp.exp(v))
            v = v + h*(d*jnp.exp(u) - g)
            u = u + .5*h*(a - b*jnp.exp(v))
            return u, v

        def interval(uv, _):
            uv = jax.lax.fori_loop(0, n_sub, step, uv)
            return uv, uv

        _, (us, vs) = jax.lax.scan(interval, (u0, v0), None, length=n_obs - 1)
        return jnp.concatenate([u0[None], us]), jnp.concatenate([v0[None], vs])

    return solve


def build_model(data_path=DEFAULT_DATA, ode_dt=.02, notebook_priors=False, ode_solver='tsit5'):
    """ode_solver: 'tsit5' (diffrax, fixed step ode_dt) or 'verlet' (log-space
    Stormer-Verlet splitting, step <= ode_dt dividing the observation spacing)."""
    if ode_dt <= 0:
        raise ValueError('ode_dt must be positive')
    if ode_solver not in ('tsit5', 'verlet'):
        raise ValueError("ode_solver must be 'tsit5' or 'verlet'")
    ts_np, hare, lynx = load_data(data_path)
    ts, hare, lynx = map(jnp.asarray, (ts_np, hare, lynx))
    mean = jnp.array([1., .05, 1., .05, jnp.log(10.), jnp.log(10.), -1.])
    sd = jnp.array([.5, .05, .5, .05, 1., 1., 1.])

    def rhs(t, y, args):
        x, z = y
        a, b, g, d = args
        return a*x - b*x*z, -g*z + d*x*z

    if ode_solver == 'verlet':
        spacing = np.diff(ts_np)
        if not np.allclose(spacing, spacing[0]):
            raise ValueError("ode_solver='verlet' needs equally spaced observations")
        verlet = gen_verlet_log_solve(len(ts_np), float(spacing[0]), ode_dt)

        def log_predict(phi):
            # initial conditions are log-normal, so phi[4:6] are already log states
            return verlet(jnp.exp(phi[:4]), phi[4], phi[5])
    else:
        def log_predict(phi):
            prey, predator = predict(phi)
            return jnp.log(prey), jnp.log(predator)

    def predict(phi):
        if ode_solver == 'verlet':
            return tuple(jnp.exp(w) for w in log_predict(phi))
        theta = jnp.exp(phi)
        sol = diffeqsolve(ODETerm(rhs), Tsit5(), t0=ts[0], t1=ts[-1],
                         dt0=ode_dt, y0=(theta[4], theta[5]), args=theta[:4],
                         saveat=SaveAt(ts=ts), max_steps=100000, throw=False)
        return sol.ys

    def logposterior(phi):
        theta = jnp.exp(phi)
        log_prey, log_predator = log_predict(phi)
        ll = norm.logpdf(jnp.log(hare), log_prey, theta[-1]).sum()
        ll += norm.logpdf(jnp.log(lynx), log_predator, theta[-1]).sum()
        # Explicit legacy switch makes the notebook's prior bugs reproducible.
        normal_sd = mean[:4] if notebook_priors else sd[:4]
        lognormal_mean = sd[4:] if notebook_priors else mean[4:]
        lp = norm.logpdf(theta[:4], mean[:4], normal_sd).sum() + phi[:4].sum()
        lp += norm.logpdf(phi[4:], lognormal_mean, sd[4:]).sum()
        return ll + lp

    center = jnp.concatenate((jnp.log(mean[:4]), mean[4:]))
    return logposterior, predict, center
