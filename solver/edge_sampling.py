"""Sample static variables on SU2 wall-normal rays and evaluate the inviscid cone there."""

from math import cos, radians, sin, tan

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from physics import ANGLE, CP, GAMMA, R, Edge, conical_edge, integrate_polar, shock_state, viscosity
from postprocess import load_su2_vtu
from prepare import GRIDS, R_FAR, radial_fraction

PRIMARY = "1.50_delta99"
DEFINITIONS = (
    ("delta99", 0.99, 1.0),
    ("delta99_5", 0.995, 1.0),
    ("1.25_delta99", 0.99, 1.25),
    (PRIMARY, 0.99, 1.5),
    ("2.00_delta99", 0.99, 2.0),
)


def edge_state(temperature, pressure, speed, shock_deg):
    return Edge(
        shock_deg, float(temperature), float(pressure), float(pressure / (R * temperature)),
        float(speed), float(speed / np.sqrt(GAMMA * R * temperature)), float(viscosity(temperature)),
    )


class ConicalField:
    """Taylor–Maccoll solution between the wall and the weak shock."""

    def __init__(self, flow):
        self.wall = conical_edge(flow)
        self.flow = flow
        self.beta = radians(self.wall.shock_deg)
        self.polar = integrate_polar(self.beta, flow).sol
        _, p_ratio, rho_ratio = shock_state(self.beta, flow)
        self.p2 = flow.pressure * p_ratio
        self.t2 = flow.temperature * p_ratio / rho_ratio

    def shock_gap(self, s):
        return s * tan(self.beta - ANGLE)

    def at_normal(self, s, n):
        """Return components tangent and normal to the cone, static T and p."""
        phi = np.arctan(np.asarray(n) / s)
        vr, vt = self.polar(ANGLE + phi)
        ut = self.flow.max_speed * (vr * np.cos(phi) - vt * np.sin(phi))
        un = self.flow.max_speed * (vr * np.sin(phi) + vt * np.cos(phi))
        temperature = self.flow.total_temperature * (1 - vr**2 - vt**2)
        pressure = self.p2 * (temperature / self.t2)**(GAMMA / (GAMMA - 1))
        return np.stack((ut, un, temperature, pressure), axis=-1)


class FlowField:
    """Interpolate on the original structured grid using x and radial grid fraction."""

    def __init__(self, path, grid, flow):
        points, fields = load_su2_vtu(path)
        nr = GRIDS[grid][-1]
        order = np.lexsort((points[:, 1], points[:, 0]))
        x = points[order, 0].astype(float).reshape(-1, nr + 1)
        radius = points[order, 1].astype(float).reshape(x.shape)
        self.x = x[:, 0]
        self.radial = radial_fraction(nr)
        wall = np.maximum(self.x, 0) * tan(ANGLE)
        expected = wall[:, None] + (R_FAR - wall[:, None]) * self.radial
        if np.any(x != x[:, :1]) or not np.allclose(radius, expected, rtol=1e-6, atol=1e-9):
            raise ValueError(f"VTU geometry does not match the {grid} cone grid: {path}")

        u, v = fields["Velocity"][order, :2].astype(float).T
        tangent = u * cos(ANGLE) + v * sin(ANGLE)
        normal = -u * sin(ANGLE) + v * cos(ANGLE)
        scalars = np.column_stack((tangent, normal, fields["Temperature"][order], fields["Pressure"][order]))
        if not np.all(np.isfinite(scalars)) or np.any(scalars[:, 2:] <= 0):
            raise ValueError(f"Invalid primitive field in {path}")
        self.interpolate = RegularGridInterpolator((self.x, self.radial), scalars.reshape(*x.shape, 4))
        self.wall_T = scalars[:, 2].reshape(x.shape)[:, 0]
        skin = fields["Skin_Friction_Coefficient"][order].reshape(*x.shape, 3)[:, 0]
        pressure_dyn = 0.5 * flow.pressure / (R * flow.temperature) * flow.speed**2
        self.wall_tau = pressure_dyn * np.abs(skin[:, 0] * cos(ANGLE) + skin[:, 1] * sin(ANGLE))
        self.wall_q = fields["Heat_Flux"][order].reshape(x.shape)[:, 0]

    def wall_quantities(self, x):
        return tuple(float(np.interp(x, self.x, field)) for field in (self.wall_T, self.wall_tau, self.wall_q))

    def normal_profile(self, x_wall, n):
        x = x_wall - np.asarray(n) * sin(ANGLE)
        r = x_wall * tan(ANGLE) + np.asarray(n) * cos(ANGLE)
        wall = x * tan(ANGLE)
        t = np.maximum(0, (r - wall) / (R_FAR - wall))
        return self.interpolate(np.column_stack((x, t)))


def crossing(n, values, target):
    """First linearly interpolated upward crossing of a threshold."""
    candidates = np.flatnonzero(values >= target)
    if candidates.size == 0 or candidates[0] == 0:
        raise ValueError(f"Cannot locate first crossing of {target:g}")
    i = candidates[0]
    return float(np.interp(target, values[i-1:i+1], n[i-1:i+1]))


def station_edges(field, inviscid, x):
    s = x / cos(ANGLE)
    gap = inviscid.shock_gap(s)
    n = np.linspace(0, 0.72 * gap, 2401)
    cfd = field.normal_profile(x, n)
    tm = inviscid.at_normal(s, n)
    ratio = cfd[:, 0] / tm[:, 0]
    band = (n >= 0.45 * gap) & (n <= 0.60 * gap)
    reference = float(np.median(ratio[band]))
    if not 0.98 < reference < 1.02 or np.ptp(ratio[band]) > 0.005:
        raise ValueError(f"Velocity reference band is not in the smooth post-shock flow at x={x:g} m")
    normalized = ratio / reference
    d99 = crossing(n, normalized, 0.99)
    d995 = crossing(n, normalized, 0.995)
    edges = []
    for name, threshold, factor in DEFINITIONS:
        normal = (d99 if threshold == 0.99 else d995) * factor
        if normal >= n[-1]:
            raise ValueError(f"{name} sample crosses the safe post-shock interval at x={x:g} m")
        values_cfd = field.normal_profile(x, [normal])[0]
        values_tm = inviscid.at_normal(s, normal)
        ut, un, temperature, pressure = values_cfd
        ut_tm, un_tm, temperature_tm, pressure_tm = values_tm
        cfd_edge = edge_state(temperature, pressure, ut, inviscid.wall.shock_deg)
        tm_edge = edge_state(temperature_tm, pressure_tm, ut_tm, inviscid.wall.shock_deg)
        edges.append({
            "method": name, "x_wall_m": x, "s_m": s, "n_m": normal,
            "sample_x_m": x - normal*sin(ANGLE), "sample_radius_m": x*tan(ANGLE) + normal*cos(ANGLE),
            "delta99_m": d99, "delta99_5_m": d995, "TM_shock_normal_gap_m": gap,
            "n_over_TM_shock_gap": normal / gap, "outer_velocity_CFD_TM_ratio": reference,
            "reference_band_ratio_span": float(np.ptp(ratio[band])),
            "u_over_velocity_reference": float(ut / (ut_tm * reference)),
            "CFD_n_velocity_m_s": float(un), "TM_n_velocity_m_s": float(un_tm),
            "CFD_t_stagnation_temperature_K": cfd_edge.T + cfd_edge.U**2/(2*CP),
            "TM_t_stagnation_temperature_K": tm_edge.T + tm_edge.U**2/(2*CP),
            "CFD_full_stagnation_temperature_K": cfd_edge.T + (cfd_edge.U**2 + un**2)/(2*CP),
            "TM_full_stagnation_temperature_K": tm_edge.T + (tm_edge.U**2 + un_tm**2)/(2*CP),
            "CFD": cfd_edge, "TM": tm_edge,
        })
    return edges, (n, normalized, cfd, tm)
