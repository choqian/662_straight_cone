"""First-order transverse curvature of an axisymmetric laminar boundary layer."""

from math import tan
import numpy as np
from scipy.integrate import solve_bvp

from physics import ANGLE, CP, SUTHERLAND
from similarity import chapman_rubesin, solve


def perturbation(base, *, adiabatic=False, tolerance=5e-9):
    """Solve the linear response to epsilon = ell_s cot(alpha)/s at fixed edge."""
    edge, prandtl = base.edge, base.prandtl
    eckert = edge.U**2 / (CP * edge.T)
    profile = base.solution.sol
    integral = profile.antiderivative()
    wall_integral = integral(0)[3]

    def equations(eta, state):
        f1, u1, a1, g1, b1 = state
        f, u, a, g, b = profile(eta)
        c = chapman_rubesin(g, edge, base.law)
        if base.law == "linear":
            c_g = np.zeros_like(g)
        else:
            c_g = c * (0.5/g - edge.T/(g*edge.T + SUTHERLAND))
        temperature_integral = integral(eta)[3] - wall_integral
        d1 = c_g*g1 + 2*c*temperature_integral
        u_eta = a/c
        g_eta = prandtl*b/c
        u1_eta = (a1 - d1*u_eta)/c
        g1_eta = (prandtl*b1 - d1*g_eta)/c
        a1_eta = -0.5*f*u1_eta - f1*u_eta/3 - u*u1/6
        b1_eta = (-0.5*f*g1_eta - f1*g_eta/3 - u*g1/6
                  - eckert*(d1*u_eta**2 + 2*c*u_eta*u1_eta))
        return np.vstack((u1, u1_eta, a1_eta, g1_eta, b1_eta))

    def boundary(wall, outer):
        thermal_wall = wall[4] if adiabatic else wall[3]
        return np.array([wall[0], wall[1], thermal_wall, outer[1], outer[3]])

    eta = np.linspace(0, base.solution.x[-1], 401)
    result = solve_bvp(equations, boundary, eta, np.zeros((5, eta.size)), tol=tolerance, max_nodes=12000)
    if not result.success:
        raise RuntimeError(f"Curvature BVP failed: {result.message}")
    return result


def wall_correction(base, s, correction):
    ell = np.sqrt(s / (3 * base.edge.unit_re))
    epsilon = ell/(s*tan(ANGLE))
    _, _, a1, g1, b1 = correction.sol(0)
    return {
        "epsilon": epsilon,
        "delta_tau_Pa": epsilon * base.edge.mu * base.edge.U/ell * a1,
        "delta_q_W_m2": epsilon * base.edge.mu * CP * base.edge.T/ell * b1,
        "delta_Twall_K": epsilon * base.edge.T * g1,
    }


def crocco_check(edge):
    """Verify the independent curvature equations against the Pr=1 enthalpy relation."""
    base = solve(edge, 298.0, 1.0, "linear")
    solution = perturbation(base)
    eta = np.linspace(0, 20, 1000)
    u0 = base.solution.sol(eta)[1]
    _, u1, _, g1, _ = solution.sol(eta)
    ec = edge.U**2/(CP*edge.T)
    g1_exact = (1 + ec/2 - 298.0/edge.T - ec*u0)*u1
    err = float(np.max(abs(g1 - g1_exact)))
    if err > 5e-7:
        raise ValueError(f"Curvature Crocco check failed, max error={err:g}")
    return err
