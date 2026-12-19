import jax
import jax.numpy as jnp
from datatypes import QP, IntegratorConfig
from jax.numpy.linalg import qr

def gen_AndersonAccel(gg, window, tol, max_iter):
     return