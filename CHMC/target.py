"""
Description:
    Target distribution generators.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-02-16
Last Modified: 2026-12-07
Version: 0.1
"""
import jax.numpy as jnp
from datatypes import TargetDensity, PrecisionMatrix
from jax.scipy.special import gamma #output should be compatible with Jax
import jax.scipy.stats.gennorm as gennorm

def gen_gaussian(
        dim: int = 2,
        precision_matrix: PrecisionMatrix = None,
        cov: jnp.ndarray = None
) -> TargetDensity:
    if precision_matrix is not None and cov is not None:
        raise ValueError(
            "Please supply either a precision_matrix or a cov, not both"
        )
    
    if precision_matrix is None and cov is not None:
        precision_matrix = jnp.linalg.inv(cov)
    
    if precision_matrix is None and cov is None:
        precision_matrix = jnp.eye(dim)
    def target(q: jnp.ndarray) -> float:
        """Gaussian target density (unnormalized)"""
        return jnp.exp(-0.5 * jnp.dot(q, precision_matrix @ q))
    
    return target

def gen_perturb_mat(
        dim: int = 2,
        perturbation: float = 0.05
) -> PrecisionMatrix:
    prec = jnp.diag(jnp.ones(dim))
    prec += perturbation * jnp.diag(jnp.ones(dim-1), k=-1 )
    prec += perturbation * jnp.diag(jnp.ones(dim-1), k=1 )
    return prec
def gen_2D_perturb_vals(x):
    """input desired κ(A, np.inf), output is perturb val"""
    return (x-1)/(x+1)

def max_τ(target_mat):
    return 2/jnp.sqrt(jnp.max(jnp.linalg.eigvals(target_mat)))

def log_banana(qq, x0=3., y0=3., rho=0.9):
    """
    self derived banana function
    """
    assert qq.shape == (2,), 'q must be 2 dim'
    xx, yy = qq
    # mode at (x0, y0): first term needs xx = x0; then (y0 - d**2 - yy) + d**2 = y0 - yy, d = x0 - x0*rho
    out = -(xx-x0)**2 -(((y0-(x0-x0*rho)**2)-yy)+(xx-x0*rho)**2)**2
    return out


def bad_banana(q, a=1.15, b=0.5): 
    """
    maybe not this Rosebrock function aka banana...

    use this instead: 
    https://arxiv.org/pdf/1706.01435
    
    """
    assert q.shape == (2,), 'q must be 2 dim'
    q1, q2 = q[0], q[1]
    log_density = -((a - q1)**2 + b * (q2 - q1**2)**2)
    return jnp.exp(log_density)

def log_bad_banana(qq, aa=1.15, bb=0.5, rho= 0.9):
    """
    use this instead: 
        https://arxiv.org/pdf/1706.01435
    eq. 35 pp. 23
    """
    assert qq.shape == (2,), 'q must be 2 dim'
    xx, yy = qq[0], qq[1]
    out = -((1/(2*(1-rho**2)))*
            (xx**2/aa**2+aa**2*(yy-bb*xx**2/aa**2-bb*aa**2))**2
            -2*rho*(yy-bb*xx**2/aa**2-bb*aa**2))
    return out


def himmelblau(q):
    assert q.shape == (2,), 'q must be 2 dim'
    x,y = q[0], q[1]
    log_density = -((x**2+y-11)**2+(x+y**2-7)**2)
    return jnp.exp(log_density)

def fourpeaks(q):
    "coefficient is computed numerically using desmos... https://www.desmos.com/calculator/uk3ixhdkah"

    # assert q.shape == (2,), 'q must be 2 dim'
    x,y = q[0], q[1]
    log_density = -0.5*((x**2+y-2)**2+(x+y**2-2)**2)
    return 1/3.90992630367*jnp.exp(log_density)
def gen_p_gauss_pdf(β=4):
    """
    multivariate generalized gaussian distribution 


    DID NOT USE jax.scipy.stats.gennorm.pdf
    may not be as performant as hand implementation. 
    """
    def p_gauss_pdf(vec):
        log_density = -jnp.sum(vec**β)**(1/β)
        return β/(2*gamma(1/β))*jnp.exp(log_density)
    return p_gauss_pdf


def gen_p_chi_pdf(d=200, p=6):
    def pdf(x):
        coeff = (p**(1-d/p))/gamma(d/p)
        log_density = (d-1)*jnp.log(jnp.abs(x))-(1/p)*jnp.abs(x)**p
        return coeff*jnp.exp(log_density)
    return pdf

def neals_funnel_logpdf(q):
    """
    q[0]  = yy
    q[1:] = x_1, ..., x_9

    yy ~ Normal(0, 3)
    x_i | y ~ Normal(0, exp(yy))
    """
    yy = q[0]
    xs = q[1:]

    # log p(yy)
    log_p_yy = (
        -0.5 * (yy / 3.0)**2
        # UNNORMALIZED****
        # - jnp.log(3.0)  
        # - 0.5 * jnp.log(2.0 * jnp.pi) 
    )

    # Variance of each x_i is exp(v)
    log_p_xs_given_yy = jnp.sum(
        -0.5 * xs**2 * jnp.exp(-yy)
        - 0.5 * yy
        # UNNORMALIZED
        # - 0.5 * jnp.log(2.0 * jnp.pi)
    )

    return log_p_yy + log_p_xs_given_yy

def lotka_volterra(t, y, ):
    # TODO
    return None