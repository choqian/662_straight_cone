"""Solve the Mangler/Dorodnitsyn boundary-layer problem and its exact limits."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_bvp
from scipy.optimize import brentq

from physics import CP, Edge, viscosity


@dataclass
class Similarity:
    solution: object
    edge: Edge
    wall_temperature: float
    prandtl: float
    law: str

    def properties(self):
        _, _, stress, _, heat = self.solution.sol(0.0)
        return {
            "C_wall": float(chapman_rubesin(self.wall_temperature / self.edge.T, self.edge, self.law)),
            "Cf_sqrt_Re": 2 * sqrt(3) * float(stress),
            "H_sqrt_Re": sqrt(3) * float(heat),
        }

    def profile(self, count=2001):
        eta = np.linspace(0, self.solution.x[-1], count)
        _, velocity, _, temperature, _ = self.solution.sol(eta)
        y_scaled = cumulative_trapezoid(temperature, eta, initial=0)
        return eta, y_scaled, velocity, temperature

    def station(self, s):
        edge = self.edge
        reynolds = edge.unit_re * s
        length_scale = sqrt(s / (3 * edge.unit_re))
        props = self.properties()
        cf = props["Cf_sqrt_Re"] / sqrt(reynolds)
        dynamic_pressure = 0.5 * edge.rho * edge.U**2
        q = props["H_sqrt_Re"] * edge.rho * edge.U * CP * edge.T / sqrt(reynolds)
        _, y_scaled, velocity, _ = self.profile()
        delta99 = np.interp(0.99, velocity, y_scaled) * length_scale
        return {
            "s_m": s, "Re_s": reynolds, "similarity_length_m": length_scale,
            "delta99_m": float(delta99), "Cf": cf, "tau_Pa": cf * dynamic_pressure, "q_W_m2": q,
        }


def chapman_rubesin(g, edge, law):
    if law == "linear":
        return np.ones_like(g)
    if law == "sutherland":
        return viscosity(g * edge.T) / (edge.mu * g)
    raise ValueError(f"Unknown viscosity law: {law}")


def solve(edge, wall_temperature, prandtl, law="sutherland", eta_max=20, tolerance=2e-9):
    adiabatic = wall_temperature is None
    eckert = edge.U**2 / (CP * edge.T)
    gw = 1 + sqrt(prandtl) * eckert / 2 if adiabatic else wall_temperature / edge.T

    def equations(eta, state):
        f, u, stress, g, heat = state
        c = chapman_rubesin(g, edge, law)
        d_u = stress / c
        d_g = prandtl * heat / c
        return np.vstack((u, d_u, -0.5 * f * d_u, d_g, -0.5 * f * d_g - eckert * stress * d_u))

    def boundary(wall, outer):
        thermal = wall[4] if adiabatic else wall[3] - gw
        return np.array([wall[0], wall[1], thermal, outer[1] - 1, outer[3] - 1])

    eta = np.linspace(0, eta_max, 251)
    decay = np.exp(-0.45 * eta)
    u_init = 1 - decay
    g_init = gw + (1 - gw) * u_init + 0.5 * eckert * u_init * (1 - u_init)
    c_init = chapman_rubesin(g_init, edge, law)
    guess = np.vstack((
        eta - u_init / 0.45, u_init, 0.45 * c_init * decay, g_init,
        c_init * 0.45 * decay * (1 - gw + 0.5 * eckert * (1 - 2 * u_init)) / prandtl,
    ))
    solution = solve_bvp(equations, boundary, eta, guess, tol=tolerance, max_nodes=12000)
    if not solution.success:
        raise RuntimeError(f"Similarity BVP failed: {solution.message}")
    actual_wall_temperature = float(solution.sol(0)[3] * edge.T) if adiabatic else wall_temperature
    return Similarity(solution, edge, actual_wall_temperature, prandtl, law)


def verify(edge):
    """Compare with Blasius (published) and Crocco (NACA TR 1293 §Analysis)."""
    wall_temperature = 298.0
    linear = solve(edge, wall_temperature, 1.0, "linear")
    eta, _, u, g = linear.profile()
    total_enthalpy = g + (edge.U**2 / (2 * CP * edge.T)) * u**2
    gw = wall_temperature / edge.T
    analytic = gw + (1 + edge.U**2 / (2 * CP * edge.T) - gw) * u
    cf_wall = float(linear.solution.sol(0)[2])
    crocco_error = float(np.max(abs(total_enthalpy - analytic)))
    # The NASA LAVA paper gives the reference coefficient to six decimal places.
    if abs(cf_wall - 0.332057) > 5e-7 or crocco_error > 5e-8:
        raise RuntimeError("The Blasius or Crocco verification failed")
    return {
        "fpp_zero": cf_wall, "published_fpp_zero": 0.332057,
        "max_crocco_error": crocco_error,
        "linear_pr1_wall": linear.properties(),
        "nodes": int(linear.solution.x.size),
    }


def recovery_temperature(edge, prandtl):
    return brentq(lambda tw: solve(edge, tw, prandtl).solution.sol(0)[4], edge.T, 2 * (edge.T + edge.U**2 / (2 * CP)))
