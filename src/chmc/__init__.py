"""
Description:
    chmc: Hamiltonian Monte Carlo with leapfrog proposals, and conservative HMC
    (CHMC) with implicit AVF proposals solved by FPI, Anderson acceleration or Newton.
    USE THE CORRECT ENVIRONMENT:  HMC-Research

Author: John Gallagher
Created: 2026-12-19
Last Modified: 2026-12-19
Version: 0.3.0
"""

from chmc.datatypes import (
    METHODS,
    QP,
    ChainState,
    DebugInfo,
    IntegratorConfig,
    IntegratorInfo,
    SampleRecord,
    SolveInfo,
    build_configs,
    config_for,
)
from chmc.hamiltonian import (
    DenseMass,
    DiagMass,
    Hamiltonian,
    IdentityMass,
    dense_mass,
    diag_mass,
    identity_mass,
)
from chmc.integrator import build_integrator
from chmc.model import Model, Param, interval, positive, real
from chmc.ode import ODE, solve
from chmc.sampler import (
    build_kernel,
    extract_energy,
    extract_momenta,
    extract_positions,
    init_chain,
    sample,
)
from chmc.target import Target, fill_derivatives

__all__ = [
    "METHODS",
    "ODE",
    "QP",
    "ChainState",
    "DebugInfo",
    "DenseMass",
    "DiagMass",
    "Hamiltonian",
    "IdentityMass",
    "IntegratorConfig",
    "IntegratorInfo",
    "Model",
    "Param",
    "SampleRecord",
    "SolveInfo",
    "Target",
    "build_configs",
    "build_integrator",
    "build_kernel",
    "config_for",
    "dense_mass",
    "diag_mass",
    "extract_energy",
    "extract_momenta",
    "extract_positions",
    "fill_derivatives",
    "identity_mass",
    "init_chain",
    "interval",
    "positive",
    "real",
    "sample",
    "solve",
]
