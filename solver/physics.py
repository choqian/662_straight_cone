"""Geometry, gas properties and Taylor–Maccoll edge conditions in SI units."""

from dataclasses import asdict, dataclass
from math import asin, cos, radians, sin, sqrt, tan

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ANGLE = radians(5.0)
LENGTH = 0.1524
GAMMA = 1.4
R = 287.058
CP = GAMMA * R / (GAMMA - 1)
MU_REF = 1.716e-5
T_REF = 273.15
SUTHERLAND = 110.4
PR_AIR = 0.72
M_INF = 6.0
T0 = 430.0
P0 = 300_000.0
WALL_TEMPERATURES = {"baseline": 298.0, "warm": 360.0}
STATIONS = (0.25, 0.50, 0.75)


@dataclass(frozen=True)
class Freestream:
    mach: float
    total_temperature: float
    total_pressure: float

    @property
    def temperature(self):
        return self.total_temperature / (1 + 0.5 * (GAMMA - 1) * self.mach**2)

    @property
    def pressure(self):
        return self.total_pressure * (self.temperature / self.total_temperature)**(GAMMA / (GAMMA - 1))

    @property
    def speed(self):
        return self.mach * sqrt(GAMMA * R * self.temperature)

    @property
    def max_speed(self):
        return sqrt(2 * CP * self.total_temperature)


BASELINE = Freestream(M_INF, T0, P0)
T_INF, P_INF, U_INF = BASELINE.temperature, BASELINE.pressure, BASELINE.speed


def viscosity(temperature):
    """Sutherland dynamic viscosity in Pa s."""
    return MU_REF * (temperature / T_REF)**1.5 * (T_REF + SUTHERLAND) / (
        temperature + SUTHERLAND
    )


@dataclass(frozen=True)
class Edge:
    shock_deg: float
    T: float
    p: float
    rho: float
    U: float
    M: float
    mu: float

    @property
    def unit_re(self):
        return self.rho * self.U / self.mu

    def as_dict(self):
        return {**asdict(self), "unit_re": self.unit_re}


def polar_velocity_rhs(theta, velocities):
    vr, vt = velocities
    a2 = 0.5 * (GAMMA - 1) * (1 - vr**2 - vt**2)
    return (
        vt,
        (vr * vt**2 - a2 * (2 * vr + vt / tan(theta))) / (a2 - vt**2),
    )


def shock_state(beta, flow):
    mn_sq = (flow.mach * sin(beta))**2
    density_ratio = (GAMMA + 1) * mn_sq / ((GAMMA - 1) * mn_sq + 2)
    pressure_ratio = 1 + 2 * GAMMA / (GAMMA + 1) * (mn_sq - 1)
    vr = flow.speed * cos(beta) / flow.max_speed
    vt = -flow.speed * sin(beta) / (flow.max_speed * density_ratio)
    return (vr, vt), pressure_ratio, density_ratio


def tangency_event(theta, velocities):
    return velocities[1]


tangency_event.terminal = True
tangency_event.direction = 1


def integrate_polar(beta, flow, half_angle=ANGLE):
    initial, _, _ = shock_state(beta, flow)
    state = solve_ivp(
        polar_velocity_rhs, (beta, half_angle), initial, dense_output=True,
        events=tangency_event, rtol=2e-10, atol=2e-12,
    )
    if not state.success:
        raise RuntimeError(f"Taylor–Maccoll integration failed at beta={beta}: {state.message}")
    return state


def conical_edge(flow=BASELINE, half_angle=ANGLE):
    """Return the first (weak-shock) solution above the Mach angle."""
    lower = max(asin(1 / flow.mach), half_angle) + radians(0.01)
    # This upper bound brackets the weak shock for both geometries tested here.
    upper = radians(16)
    def residual(beta):
        polar = integrate_polar(beta, flow, half_angle)
        if polar.t_events[0].size:
            return polar.t[-1] - half_angle
        return polar.y[1, -1]

    beta = brentq(residual, lower, upper, xtol=1e-13)
    polar = integrate_polar(beta, flow, half_angle)
    surface_vr, surface_vt = polar.y[:, -1]
    if abs(surface_vt) > 1e-9:
        raise RuntimeError("Nonzero polar velocity at the cone wall")
    _, p_ratio, rho_ratio = shock_state(beta, flow)
    t_postshock = flow.temperature * p_ratio / rho_ratio
    temperature = flow.total_temperature * (1 - surface_vr**2)
    pressure = flow.pressure * p_ratio * (temperature / t_postshock)**(GAMMA / (GAMMA - 1))
    speed = flow.max_speed * surface_vr
    edge = Edge(
        np.degrees(beta), temperature, pressure, pressure / (R * temperature),
        speed, speed / sqrt(GAMMA * R * temperature), viscosity(temperature),
    )
    return edge


if __name__ == "__main__":
    import json

    print(json.dumps(conical_edge().as_dict(), indent=2))
