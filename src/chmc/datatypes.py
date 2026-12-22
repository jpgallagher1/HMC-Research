"""
Description:
    Core data structures for CHMC: the phase-space point QP, solver and
    integrator diagnostics, the chain state, and IntegratorConfig.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Iterable
from typing import NamedTuple

from jax import Array


class QP(NamedTuple):
    """
    Phase-space point (q, p): position qq and momentum pp, each shape (..., dim).
    Two pytree leaves, so qp.qq and qp.pp are free to read.
    """

    qq: Array
    pp: Array

    @property
    def dim(self) -> int:
        """Dimension of position space."""
        return self.pp.shape[-1]


class SolveInfo(NamedTuple):
    """
    Result of one implicit solve.
        n_iter:     updates made (0 if the starting guess already met tol)
        resid_norm: stopping error at the returned iterate
        converged:  resid_norm is finite and <= tol
    """

    n_iter: Array
    resid_norm: Array
    converged: Array


class IntegratorInfo(NamedTuple):
    """
    Diagnostics for a whole trajectory, summed over its steps.
        total_iters:   solver updates over all steps
        max_resid:     largest resid_norm of any step
        all_converged: every step converged
        logdet:        Σ log|det J| over the steps (0 unless config.logdet)
    """

    total_iters: Array
    max_resid: Array
    all_converged: Array
    logdet: Array


class DebugInfo(NamedTuple):
    """
    Step-by-step record of a trajectory (config.debug=True), leading axis n_steps.
        traj:         QP after each step
        step_info:    SolveInfo of each step
        logdet:       Σ log|det J|
        step_logdets: log|det J| of each step
        step_signs:   sign(det J) of each step
    """

    traj: QP
    step_info: SolveInfo
    logdet: Array
    step_logdets: Array
    step_signs: Array


class ChainState(NamedTuple):
    """
    Chain state carried between transitions.
        qp: current point (pp is the last momentum, kept for diagnostics only)
        U0: U(qq), cached so a transition only evaluates U at the proposal
    """

    qp: QP
    U0: Array


class SampleRecord(NamedTuple):
    """
    Output of one transition.
        qp:        chain point after the transition
        delta_H:   H(proposal) - H(start)
        accepted:  proposal accepted
        finite:    proposal, U(proposal), delta_H and logdet are all finite
        logdet:    log|det J| of the proposal map
        total_iters, max_resid, all_converged: IntegratorInfo of the proposal
    """

    qp: QP
    delta_H: Array
    accepted: Array
    finite: Array
    logdet: Array
    total_iters: Array
    max_resid: Array
    all_converged: Array


class IntegratorConfig(NamedTuple):
    """
    Integrator settings. Every field is static under jit.
        tau, horizon, n_steps: step size τ, trajectory length T = n_steps τ, number of steps
        integrator:    'leapfrog' or 'avf'
        solver:        None for leapfrog; for AVF one of
                       'fpi', 'aa', 'newton_cg', 'newton_gmres', 'newton_dense'
        tol, max_iter: stopping tolerance and update cap for each AVF step
        lin_tol, lin_max_iter: CG/GMRES tolerance and iteration (GMRES: restart) cap
                       for each Newton update
        aa_hist, aa_beta: Anderson history length m and mixing β
        n_pts:         Gauss-Legendre nodes in ḡ (n_pts = 1 is implicit midpoint)
        logdet:        accumulate log|det J| of the AVF map
        debug:         record every step (DebugInfo) instead of a summary (IntegratorInfo)
        reject_unconverged: the kernel rejects a proposal with any unconverged step
        residual_norm: AVF stopping norm, 'position', 'scaled' or 'mass'
                       (see avf_step; must be set unless M = I)
    """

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


# Experiment label -> (integrator, solver)
METHODS = {
    "LF": ("leapfrog", None),
    "FPI": ("avf", "fpi"),
    "AA": ("avf", "aa"),
    "Newton": ("avf", "newton_cg"),
    "NewtonGMRES": ("avf", "newton_gmres"),
    "NewtonDense": ("avf", "newton_dense"),
}


def config_for(method: str, **kwargs) -> IntegratorConfig:
    """IntegratorConfig for an experiment label in METHODS ('LF', 'AA', 'Newton', ...)."""
    integrator, solver = METHODS[method]
    return IntegratorConfig(integrator=integrator, solver=solver, **kwargs)


def build_configs(
    taus: Iterable[float], horizons: Iterable[float], **kwargs
) -> list[list[IntegratorConfig]]:
    """
    One IntegratorConfig per (T, τ) pair, with n_steps = round(T/τ) and T reset to
    n_steps τ so T = n_steps τ holds exactly.
    Returns configs[i][j] for (horizons[i], taus[j]). Extra kwargs go to every config.
    """
    taus = tuple(map(float, taus))
    configs = []
    for horizon in horizons:
        row = []
        for tau in taus:
            n_steps = int(round(horizon / tau))
            row.append(IntegratorConfig(tau, n_steps * tau, n_steps, **kwargs))
        configs.append(row)
    return configs
