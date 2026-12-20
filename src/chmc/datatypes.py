"""Phase space, solver diagnostics and static configuration for separable HMC."""

from collections.abc import Iterable
from typing import NamedTuple

from jax import Array


class PhaseState(NamedTuple):
    """Position and momentum with shape (..., dim) on separate pytree leaves."""

    pos: Array
    mom: Array

    @property
    def dim(self) -> int:
        """Return the dimension of position space."""
        return self.mom.shape[-1]


class SolveInfo(NamedTuple):
    """Nonlinear updates and true residual at the returned iterate."""

    n_iter: Array
    resid_norm: Array
    converged: Array


class IntegInfo(NamedTuple):
    """Constant-size diagnostics for an entire trajectory."""

    total_iters: Array
    max_resid: Array
    all_converged: Array
    logdet: Array


class DebugInfo(NamedTuple):
    """Post-step states, solve diagnostics and signed determinant information."""

    traj: PhaseState
    step_info: SolveInfo
    logdet: Array
    step_logdets: Array
    step_signs: Array


class ChainCarry(NamedTuple):
    """State and cached potential evaluated at state.pos."""

    state: PhaseState
    pot: Array


class SampleRecord(NamedTuple):
    """Retained state and proposal diagnostics, with delta_h = proposed minus initial."""

    state: PhaseState
    delta_h: Array
    accepted: Array
    finite: Array
    logdet: Array
    total_iters: Array
    max_resid: Array
    all_converged: Array


class IntegratorConfig(NamedTuple):
    """Static algorithm choices and default trajectory parameters."""

    tau: float
    horizon: float
    n_steps: int
    integrator: str = "leapfrog"
    solver: str | None = None
    tol: float = 1e-2
    max_iter: int = 3
    lin_tol: float = 1e-8
    lin_max_iter: int = 50
    aa_hist: int = 5
    aa_beta: float = 1.0
    n_pts: int = 4
    logdet: bool = False
    debug: bool = False
    reject_unconverged: bool = True
    residual_norm: str | None = None


METHODS = {
    "LF": ("leapfrog", None),
    "FPI": ("avf", "fpi"),
    "AA": ("avf", "aa"),
    "Newton": ("avf", "newton_cg"),
    "NewtonGMRES": ("avf", "newton_gmres"),
    "NewtonDense": ("avf", "newton_dense"),
}


def config_for(method: str, **kwargs) -> IntegratorConfig:
    """Select an integrator and solver by experiment label."""
    integrator, solver = METHODS[method]
    return IntegratorConfig(integrator=integrator, solver=solver, **kwargs)


def build_configs(
    taus: Iterable[float], horizons: Iterable[float], **kwargs
) -> list[list[IntegratorConfig]]:
    """Build a horizon-by-tau grid, rounding the requested length to whole steps."""
    stepsizes = tuple(map(float, taus))
    grid = []
    for horizon in horizons:
        row = []
        for tau in stepsizes:
            n_steps = int(round(horizon / tau))
            row.append(IntegratorConfig(tau, n_steps * tau, n_steps, **kwargs))
        grid.append(row)
    return grid
