"""
Description:
    Integrators for a separable Hamiltonian H(q, p) = U(q) + K(p):
    drift-kick-drift leapfrog, and the implicit average vector field (AVF) step,
    solved for q1 alone with momentum eliminated.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-19
Version: 0.3.0
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from chmc.datatypes import QP, DebugInfo, IntegratorConfig, IntegratorInfo, SolveInfo
from chmc.hamiltonian import Hamiltonian, IdentityMass, Mass
from chmc.solver import Iterate, anderson, fpi, newton

AVF_SOLVERS = ("fpi", "aa", "newton_cg", "newton_gmres", "newton_dense")


def gauss_legendre(n_pts: int) -> tuple[Array, Array]:
    """Gauss-Legendre nodes ti and weights wi on [0, 1], Σ wi = 1."""
    roots, weights = np.polynomial.legendre.leggauss(n_pts)
    return jnp.asarray(0.5 * (roots + 1.0)), jnp.asarray(0.5 * weights)


def segment_points(qq0: Array, qq1: Array, ti: Array) -> Array:
    """Quadrature points q_ti = (1 - ti) q0 + ti q1, shape (n_pts, dim)."""
    tt = ti.astype(qq0.dtype)[:, None]
    return (1.0 - tt) * qq0 + tt * qq1


def avf_gbar(HH: Hamiltonian, qq0: Array, qq1: Array, ti: Array, wi: Array) -> Array:
    """ḡ(q0, q1) = Σ wi ∇U((1 - ti) q0 + ti q1), the average of ∇U along the segment."""
    gradUs = jax.vmap(HH.gradU)(segment_points(qq0, qq1, ti))  # (n_pts, dim)
    return wi.astype(qq0.dtype) @ gradUs


def avf_jac(
    HH: Hamiltonian, tau: float | Array, qq0: Array, qq1: Array, ti: Array, ci: Array
) -> Callable[[Array], Array]:
    """
    Symmetric operator vv ↦ (M + τ²/2 Σ ci ∇²U(q_ti)) vv.
    With ci = wi ti it is ∂R/∂q1, the Newton Jacobian; with ci = wi (1 - ti) it is
    the matching factor for q0 (see avf_logdet).
    """
    QQ = segment_points(qq0, qq1, ti)
    cc = ci.astype(qq0.dtype)

    def matvec(vv: Array) -> Array:
        hvps = jax.vmap(HH.hvpU, in_axes=(0, None))(QQ, vv)  # ∇²U(q_ti) vv, (n_pts, dim)
        return HH.mass.dot(vv) + (0.5 * tau**2) * (cc @ hvps)

    return matvec


def avf_logdet(
    HH: Hamiltonian, tau: float | Array, qq0: Array, qq1: Array, ti: Array, wi: Array
) -> tuple[Array, Array]:
    """
    log|det J| and sign(det J) of the AVF map J = ∂(q1, p1)/∂(q0, p0).
    Eliminating p1 (a Schur complement) leaves two dim x dim factors:
        det J = det(M + τ²/2 H0) / det(M + τ²/2 H1)
        H0 = Σ wi (1 - ti) ∇²U(q_ti),    H1 = Σ wi ti ∇²U(q_ti)
    n_pts = 1 is implicit midpoint, H0 = H1, so log|det J| = 0.
    With diagonal ∇²U and M this is a sum over coordinates; otherwise both matrices
    are built from HVPs and passed to slogdet.
    At an iterate that is not an exact root this is the determinant of the exact
    implicit map there, not the derivative of the finite solver.
    """
    if ti.size == 1:
        return jnp.zeros((), qq0.dtype), jnp.ones((), qq0.dtype)
    mass = HH.mass
    QQ = segment_points(qq0, qq1, ti)
    cc = jnp.stack((wi * (1.0 - ti), wi * ti)).astype(qq0.dtype)  # rows: H0, H1 weights
    cc = 0.5 * tau**2 * cc

    if HH.diag_hessU is not None and mass.diag_M is not None:
        dd = mass.diag_M + cc @ jax.vmap(HH.diag_hessU)(QQ)  # diagonals of both factors, (2, dim)
        signs = jnp.prod(jnp.sign(dd), axis=1)
        logs = jnp.log(jnp.abs(dd))
        # Subtract per coordinate before summing to limit cancellation.
        return jnp.sum(logs[0] - logs[1]), signs[0] * signs[1]

    def columns(vv):
        hvps = jax.vmap(HH.hvpU, in_axes=(0, None))(QQ, vv)  # shared by both factors
        return mass.dot(vv) + cc @ hvps

    AA = jax.vmap(columns, out_axes=2)(jnp.eye(qq0.size, dtype=qq0.dtype))  # (2, dim, dim)
    signs, logs = jnp.linalg.slogdet(AA)
    return logs[0] - logs[1], signs[0] * signs[1]


def leapfrog_step(HH: Hamiltonian, qp: QP, tau: float | Array) -> QP:
    """
    Drift-kick-drift leapfrog, with ∇K(p) = M⁻¹ p:
        q_half = q + (τ/2) ∇K(p)
        p1     = p - τ ∇U(q_half)
        q1     = q_half + (τ/2) ∇K(p1)
    """
    qq_half = qp.qq + 0.5 * tau * HH.gradK(qp.pp)  # half step position
    pp1 = qp.pp - tau * HH.gradU(qq_half)  # full step momentum
    qq1 = qq_half + 0.5 * tau * HH.gradK(pp1)  # half step position
    return QP(qq1, pp1)


def avf_step(
    HH: Hamiltonian, qp: QP, tau: float | Array, config: IntegratorConfig
) -> tuple[QP, SolveInfo, Array, Array]:
    """
    One AVF step, with Gauss-Legendre nodes ti and weights wi on [0, 1]:
        q1 = q0 + τ M⁻¹ (p0 + p1)/2
        p1 = p0 - τ ḡ(q0, q1),    ḡ(q0, q1) = Σ wi ∇U((1 - ti) q0 + ti q1)
    Substituting p1 leaves an equation in q1 alone:
        G(q1) = q0 + τ M⁻¹ p0 - (τ²/2) M⁻¹ ḡ(q0, q1)     fixed point (fpi, aa)
        R(q1) = M (q1 - q0) - τ p0 + (τ²/2) ḡ(q0, q1)     root (newton_*), R = M (q1 - G(q1))
    The solver starts from the drift q0 + τ M⁻¹ p0. Then p1 = p0 - τ ḡ, with ḡ from
    the solver's last iterate, so momentum costs no extra ∇U evaluations.

    The stopping error at q1 is taken from e = q1 - G(q1) by config.residual_norm:
        'position'  ‖e‖        'scaled'  ‖M e‖ = ‖R(q1)‖        'mass'  √(eᵀ M e)
    The three agree when M = I; otherwise residual_norm must be set.

    Returns (QP(q1, p1), SolveInfo, log|det J|, sign det J); the last two are 0 and 1
    unless config.logdet.
    """
    mass = HH.mass
    residual_norm = config.residual_norm
    if residual_norm is None and isinstance(mass, IdentityMass):
        residual_norm = "position"
    if residual_norm not in ("position", "scaled", "mass"):
        raise ValueError("Choose residual_norm='position', 'scaled' or 'mass' for AVF")

    ti, wi = gauss_legendre(config.n_pts)
    qq0, pp0 = qp
    qq_drift = qq0 + tau * mass.inv_dot(pp0)  # predictor and starting guess
    half_tau2 = 0.5 * tau**2
    fixed_point = config.solver in ("fpi", "aa")

    def at(qq1):
        """One evaluation of ḡ at qq1, then G, R and the stopping error."""
        gbar = avf_gbar(HH, qq0, qq1, ti, wi)
        GG = qq_drift - half_tau2 * mass.inv_dot(gbar)
        RR = mass.dot(qq1 - qq0) - tau * pp0 + half_tau2 * gbar
        if residual_norm == "scaled":
            resid_norm = jnp.linalg.norm(RR)
        elif residual_norm == "mass":
            ee = qq1 - GG
            resid_norm = jnp.sqrt(jnp.dot(ee, mass.dot(ee)))
        else:
            resid_norm = jnp.linalg.norm(qq1 - GG)
        # Keep only what the solver uses; XLA drops the other one.
        if fixed_point:
            return Iterate(qq1, GG, None, resid_norm, gbar)
        return Iterate(qq1, None, RR, resid_norm, gbar)

    if config.solver == "fpi":
        last, info = fpi(at, qq_drift, config.tol, config.max_iter)
    elif config.solver == "aa":
        last, info = anderson(
            at, qq_drift, config.aa_hist, config.aa_beta, config.tol, config.max_iter
        )
    else:
        wt = wi * ti  # weights of H1, the q1 derivative of ḡ

        def jac_at(qq1):
            return avf_jac(HH, tau, qq0, qq1, ti, wt)

        precond_at = None
        if mass.diag_M is not None and HH.diag_hessU is not None:

            def precond_at(qq1):
                """Jacobi preconditioner: divide by diag(M + τ²/2 H1)."""
                hess_diags = jax.vmap(HH.diag_hessU)(segment_points(qq0, qq1, ti))
                dd = mass.diag_M + half_tau2 * (wt.astype(qq0.dtype) @ hess_diags)
                return lambda vv: vv / dd

        last, info = newton(
            at,
            jac_at,
            qq_drift,
            config.tol,
            config.max_iter,
            linsolve=config.solver.removeprefix("newton_"),
            lin_tol=config.lin_tol,
            lin_max_iter=config.lin_max_iter,
            precond_at=precond_at,
        )

    qq1, gbar = last.xx, last.extra
    pp1 = pp0 - tau * gbar
    if config.logdet:
        logdet, sign = avf_logdet(HH, tau, qq0, qq1, ti, wi)
    else:
        logdet, sign = jnp.zeros((), qq0.dtype), jnp.ones((), qq0.dtype)
    return QP(qq1, pp1), info, logdet, sign


def build_integrator(HH: Hamiltonian, config: IntegratorConfig) -> Callable:
    """
    Integrator for config.integrator ('leapfrog', or 'avf' with config.solver):
        integrate(qp, tau=None, n_steps=None, mass=None) -> (QP, IntegratorInfo)
    tau, n_steps and mass default to config.tau, config.n_steps and HH.mass. They
    may be traced, so changing them does not recompile (with config.debug, n_steps
    must stay a Python int). With config.debug the info is a DebugInfo with every step.
    """
    use_avf = config.integrator == "avf" and config.solver in AVF_SOLVERS
    use_leapfrog = config.integrator == "leapfrog" and config.solver is None
    if not (use_avf or use_leapfrog):
        raise ValueError(f"Invalid integrator/solver pair: {config.integrator}, {config.solver}")

    def integrate(
        qp: QP,
        tau: float | Array | None = None,
        n_steps: int | Array | None = None,
        mass: Mass | None = None,
    ) -> tuple[QP, IntegratorInfo | DebugInfo]:
        tau = jnp.asarray(config.tau if tau is None else tau, dtype=qp.qq.dtype)
        n_steps = config.n_steps if n_steps is None else n_steps
        HH_m = HH if mass is None else HH._replace(mass=mass)  # H with this call's M

        def step(qp):
            """One step -> (QP, SolveInfo, log|det J|, sign det J)."""
            if use_avf:
                return avf_step(HH_m, qp, tau, config)
            zero = jnp.zeros((), qp.qq.dtype)
            info = SolveInfo(jnp.int32(0), zero, jnp.asarray(True))
            return leapfrog_step(HH_m, qp, tau), info, zero, jnp.ones_like(zero)

        if config.debug:

            def body(qp, _):
                qp1, info, logdet, sign = step(qp)
                return qp1, (qp1, info, logdet, sign)

            last, (traj, infos, logdets, signs) = jax.lax.scan(body, qp, None, length=n_steps)
            return last, DebugInfo(traj, infos, jnp.sum(logdets), logdets, signs)

        def body(_, carry):
            qp, total = carry
            qp1, info, logdet, _ = step(qp)
            return qp1, IntegratorInfo(
                total.total_iters + info.n_iter,
                jnp.maximum(total.max_resid, info.resid_norm),
                total.all_converged & info.converged,
                total.logdet + logdet,
            )

        zero = jnp.zeros((), qp.qq.dtype)
        start = IntegratorInfo(jnp.int32(0), zero, jnp.asarray(True), zero)
        return jax.lax.fori_loop(0, n_steps, body, (qp, start))

    return integrate
