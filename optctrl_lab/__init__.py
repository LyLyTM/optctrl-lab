"""optctrl-lab: exact rational direct vs indirect optimal control."""

from .core import (
    control_stationarity,
    det2,
    direct_ocp,
    energy_ratio,
    indirect_explicit,
    indirect_leapfrog,
    indirect_ocp,
    max_diff,
    ocp_cost,
    rk_symplectic_defect,
    scheme_matrix,
    solve_linear,
    theta_jacobian_det,
)

__all__ = [
    "control_stationarity",
    "det2",
    "direct_ocp",
    "energy_ratio",
    "indirect_explicit",
    "indirect_leapfrog",
    "indirect_ocp",
    "max_diff",
    "ocp_cost",
    "rk_symplectic_defect",
    "scheme_matrix",
    "solve_linear",
    "theta_jacobian_det",
]
