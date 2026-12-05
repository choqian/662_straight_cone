"""Compare steady SU2 results with the straight-cone boundary-layer similarity solution."""

import argparse
import csv
import json
from math import cos, sin, sqrt, tan
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator

from physics import (
    ANGLE, CP, LENGTH, PR_AIR, P_INF, R, STATIONS, T_INF, U_INF,
    WALL_TEMPERATURES, conical_edge,
)
from prepare import GRIDS, R_FAR, radial_fraction
from similarity import recovery_temperature, solve, verify


def load_su2_vtu(path):
    """Read SU2 8.4's uncompressed, raw-appended VTK point data."""
    raw = path.read_bytes()
    start = raw.index(b"<AppendedData")
    header = ET.fromstring(raw[:start] + b"</VTKFile>")
    if header.get("compressor") or header.get("header_type") not in ("UInt32", "UInt64"):
        raise ValueError(f"Unsupported VTU layout in {path}")
    endianness = {"LittleEndian": "<", "BigEndian": ">"}[header.attrib["byte_order"]]
    int_dtype = np.dtype(endianness + ("u8" if header.get("header_type") == "UInt64" else "u4"))
    base = raw.index(b"_", start) + 1
    piece = header.find("./UnstructuredGrid/Piece")
    npoints = int(piece.attrib["NumberOfPoints"])

    def data(node):
        dtype = np.dtype(endianness + {"Float32": "f4", "Float64": "f8"}[node.attrib["type"]])
        cols = int(node.get("NumberOfComponents", 1))
        offset = base + int(node.attrib["offset"])
        byte_count = np.frombuffer(raw, dtype=int_dtype, offset=offset, count=1)[0]
        if byte_count != npoints * cols * dtype.itemsize:
            raise ValueError(f"Wrong VTU point field size for {node.get('Name')} in {path}")
        values = np.frombuffer(raw, dtype=dtype, offset=offset + int_dtype.itemsize, count=npoints * cols)
        return values.reshape(npoints, cols) if cols > 1 else values

    points = data(piece.find("./Points/DataArray"))
    arrays = {field.attrib["Name"]: data(field) for field in piece.findall("./PointData/DataArray")}
    return points, arrays


def load_history(path):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream, skipinitialspace=True))
    names = [field.strip().strip('"') for field in rows[0]]
    result = dict(zip(names, np.asarray(rows[1:], dtype=float).T, strict=True))
    if not np.all(np.isfinite(list(result.values()))):
        raise ValueError(f"Non-finite residuals in {path}")
    return result


def load_case(directory):
    metadata = json.loads((directory / "case.json").read_text())
    solver_log = directory / "solver.log"
    if "Exit Success (SU2_CFD)" not in solver_log.read_text():
        raise ValueError(f"SU2 did not finish the second-order stage in {directory}")
    history = load_history(directory / "history.csv")
    points, data = load_su2_vtu(directory / "flow.vtu")
    nup, nwall, nr = GRIDS[metadata["grid"]]
    ncols = nup + nwall + 1
    order = np.lexsort((points[:, 1], points[:, 0]))
    x = points[order, 0].astype(float).reshape(ncols, nr + 1)
    y = points[order, 1].astype(float).reshape(x.shape)
    if np.any(x != x[:, :1]) or np.any(np.diff(y, axis=1) <= 0):
        raise ValueError(f"Output points do not match the structured mesh in {directory}")
    axis_x = x[:, 0]
    wall_y = np.maximum(axis_x, 0) * tan(ANGLE)
    t = radial_fraction(nr)
    if not np.allclose(y, wall_y[:, None] + (R_FAR - wall_y[:, None]) * t, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Output coordinates disagree with mesh dimensions in {directory}")
    for name in ("Temperature", "Density", "Pressure"):
        if not np.all(np.isfinite(data[name]) & (data[name] > 0)):
            raise ValueError(f"Invalid {name} in {directory}")
    return metadata, history, axis_x, t, {name: values[order].reshape((*x.shape, *values.shape[1:]))
                                         for name, values in data.items()}


def compare_case(directory, similarity):
    meta, history, axis_x, t, fields = load_case(directory)
    e = similarity.edge
    wall_speed = fields["Velocity"][..., 0] * cos(ANGLE) + fields["Velocity"][..., 1] * sin(ANGLE)
    velocity = wall_speed / e.U
    temperature = fields["Temperature"] / e.T
    pressure = fields["Pressure"]
    rho = fields["Density"]
    interp = RegularGridInterpolator(
        (axis_x, t), np.stack((velocity, temperature, pressure, rho), axis=-1)
    )
    fw = fields["Skin_Friction_Coefficient"][:, 0]
    wall_cf = np.abs(fw[:, 0] * cos(ANGLE) + fw[:, 1] * sin(ANGLE))
    tau = wall_cf * (0.5 * P_INF / (R * T_INF) * U_INF**2)
    wall_q = fields["Heat_Flux"][:, 0]
    if not np.all(np.isfinite(tau)) or not np.all(np.isfinite(wall_q)):
        raise ValueError(f"Non-finite wall output in {directory}")
    _, bl_y, bl_u, bl_t = similarity.profile()
    rows = []
    profiles = []
    for fraction in STATIONS:
        x_wall = fraction * LENGTH
        analytical = similarity.station(x_wall / cos(ANGLE))
        n = np.linspace(0, 1.75 * analytical["delta99_m"], 176)
        x = x_wall - n * sin(ANGLE)
        y = x_wall * tan(ANGLE) + n * cos(ANGLE)
        y_lower = x * tan(ANGLE)
        coordinates = np.column_stack((x, (y - y_lower) / (R_FAR - y_lower)))
        coordinates[0, 1] = 0.0
        u, g, p, density = interp(coordinates).T
        n_scaled = n / analytical["similarity_length_m"]
        eta_cfd = cumulative_trapezoid(density / e.rho, n_scaled, initial=0)
        u_ref = np.interp(n_scaled, bl_y, bl_u)
        g_ref = np.interp(n_scaled, bl_y, bl_t)
        shear = np.interp(x_wall, axis_x, tau)
        q = np.interp(x_wall, axis_x, wall_q)
        interior = n <= 1.25 * analytical["delta99_m"]
        delta_local = float("nan")
        crosses = np.flatnonzero(u >= 0.99 * u[-1])
        if crosses.size and crosses[0] > 0:
            i = crosses[0]
            delta_local = float(np.interp(0.99 * u[-1], u[i-1:i+1], n[i-1:i+1]))
        wall_pressure = np.interp(x_wall, axis_x, pressure[:, 0])
        rows.append({
            "case": meta["case"], "grid": meta["grid"], "cells": meta["cells"],
            "x_over_L": fraction, **analytical, "tau_cfd_Pa": shear, "q_cfd_W_m2": q,
            "tau_error_pct": 100 * (shear / analytical["tau_Pa"] - 1),
            "q_error_pct": 100 * (q / analytical["q_W_m2"] - 1),
            "T_wall_node_cfd_K": np.interp(x_wall, axis_x, fields["Temperature"][:, 0]),
            "p_wall_cfd_Pa": wall_pressure, "p_wall_error_pct": 100 * (wall_pressure / e.p - 1),
            "probe_p_cfd_Pa": p[-1], "probe_U_over_Ue": u[-1], "probe_T_over_Te": g[-1],
            "u_profile_RMSE_over_Ue": np.sqrt(np.mean((u[interior] - u_ref[interior])**2)),
            "T_profile_RMSE_K": e.T * np.sqrt(np.mean((g[interior] - g_ref[interior])**2)),
            "delta99_local_cfd_m": delta_local,
            "rms_rho": history["rms[Rho]"][-1], "rms_energy": history["rms[RhoE]"][-1],
            "rho_drop_decades": history["rms[Rho]"][0] - history["rms[Rho]"][-1],
            "energy_drop_decades": history["rms[RhoE]"][0] - history["rms[RhoE]"][-1],
            "iterations": int(history["Inner_Iter"][-1] + 1),
        })
        profiles.extend(zip(
            [fraction] * len(n), n, n_scaled, eta_cfd, u, g, p, u_ref, g_ref, strict=True,
        ))
    return rows, profiles, history


def write_rows(path, names, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


def write_dicts(path, rows):
    write_rows(path, list(rows[0]), (row.values() for row in rows))


def style_axes(axes):
    for ax in np.ravel(axes):
        ax.grid(color="#d7dee4", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)


def plot_theory(output, solutions):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65), layout="constrained")
    colors = ("#136682", "#b34f31")
    for (name, sim), color in zip(solutions.items(), colors, strict=True):
        _, scaled_y, u, g = sim.profile()
        label = rf"$T_w={sim.wall_temperature:.0f}$ K"
        axes[0].plot(scaled_y, u, color=color, label=label)
        axes[1].plot(scaled_y, g, color=color, label=label)
    axes[0].set(ylabel=r"$u/U_e$", xlim=(0, 26))
    axes[1].set(ylabel=r"$T/T_e$", xlim=(0, 26))
    for ax in axes:
        ax.set_xlabel(r"Scaled wall-normal distance $n/ell_s$")
    axes[1].legend(frameon=False)
    style_axes(axes)
    fig.savefig(output / "similarity_profiles.pdf")
    plt.close(fig)


def plot_cfd(output, comparison):
    if not comparison:
        return
    baseline = [value for key, value in comparison.items() if key.startswith("baseline-")]
    if not baseline:
        return
    rows, profiles, _ = max(baseline, key=lambda value: value[0][0]["cells"])
    grid = rows[0]["grid"]
    arr = np.asarray(profiles)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), layout="constrained")
    colors = ("#136682", "#b34f31", "#4b6b32")
    for fraction, color in zip(STATIONS, colors, strict=True):
        subset = arr[arr[:, 0] == fraction]
        for axis, cfd_col, bl_col in zip(axes, (4, 5), (7, 8), strict=True):
            axis.plot(1000 * subset[:, 1], subset[:, bl_col], color=color, linewidth=1.2)
            axis.plot(1000 * subset[::8, 1], subset[::8, cfd_col], color=color,
                      marker="o", markersize=2.5, linestyle="none",
                      label=rf"SU2 $x/L={fraction:.2f}$")
    axes[0].set_ylabel(r"$u_t/U_e$")
    axes[1].set_ylabel(r"$T/T_e$")
    for ax in axes:
        ax.set_xlabel(r"Wall-normal distance $n$ (mm)")
    axes[1].legend(frameon=False, fontsize=8)
    style_axes(axes)
    fig.savefig(output / "cfd_profiles.pdf", metadata={"Title": f"{grid} SU2 profiles and similarity"})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), layout="constrained")
    for label, (grid_rows, _, history) in comparison.items():
        for axis, field in zip(axes, ("rms[Rho]", "rms[RhoE]"), strict=True):
            axis.plot(history["Inner_Iter"] + 1, history[field] - history[field][0],
                      linewidth=1.1, label=label)
    axes[0].set_ylabel(r"$\Delta\log_{10}\mathrm{RMS}(\rho)$")
    axes[1].set_ylabel(r"$\Delta\log_{10}\mathrm{RMS}(\rho E)$")
    for ax in axes:
        ax.set_xlabel("Second-order iteration")
    axes[1].legend(frameon=False, fontsize=8)
    style_axes(axes)
    fig.savefig(output / "cfd_residuals.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", type=Path, nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    e = conical_edge()
    solutions = {name: solve(e, temp, PR_AIR) for name, temp in WALL_TEMPERATURES.items()}
    theory_rows = []
    metadata = {"edge": e.as_dict(), "verification": verify(e),
                "recovery_temperature_K": recovery_temperature(e, PR_AIR),
                "cfd_cases": [], "similarity": {}}
    for name, sim in solutions.items():
        truncated = solve(e, sim.wall_temperature, PR_AIR, eta_max=16)
        eta, y, u, g = sim.profile()
        metadata["similarity"][name] = {
            **sim.properties(), "wall_temperature_K": sim.wall_temperature,
            "eta_max": float(eta[-1]), "nodes": int(sim.solution.x.size),
            "eta16_max_wall_coefficient_difference": max(
                abs(sim.properties()[key] - truncated.properties()[key])
                for key in ("Cf_sqrt_Re", "H_sqrt_Re")
            ),
        }
        write_rows(args.output / f"similarity_{name}.csv",
                   ("eta", "n_over_length_scale", "u_over_Ue", "T_over_Te"),
                   zip(eta, y, u, g, strict=True))
        for fraction in STATIONS:
            theory_rows.append({"case": name, "x_over_L": fraction,
                                **sim.station(fraction * LENGTH / cos(ANGLE))})
    write_dicts(args.output / "similarity_stations.csv", theory_rows)
    plot_theory(args.output, solutions)

    comparison = {}
    cfd_rows = []
    for directory in args.cases:
        meta = json.loads((directory / "case.json").read_text())
        label = f'{meta["case"]}-{meta["grid"]}'
        if label in comparison:
            raise ValueError(f"Duplicate comparison case {label}")
        rows, profiles, history = compare_case(directory, solutions[meta["case"]])
        comparison[label] = rows, profiles, history
        cfd_rows.extend(rows)
        write_rows(args.output / f"profiles_{label}.csv",
                   ("x_over_L", "n_m", "n_over_length_scale", "eta_cfd", "u_cfd_over_Ue",
                    "T_cfd_over_Te", "p_cfd_Pa", "u_similarity_over_Ue", "T_similarity_over_Te"),
                   profiles)
        write_rows(args.output / f"residuals_{label}.csv",
                   history.keys(), zip(*history.values(), strict=True))
        metadata["cfd_cases"].append(label)
    if cfd_rows:
        write_dicts(args.output / "cfd_stations.csv", cfd_rows)
    plot_cfd(args.output, comparison)
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
