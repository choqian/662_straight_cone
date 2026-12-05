"""Create a reproducible, positive-area axisymmetric SU2 quadrilateral mesh."""

import argparse
import json
from math import ceil, tan
from pathlib import Path

import numpy as np

from physics import (
    ANGLE, BASELINE, GAMMA, LENGTH, MU_REF, PR_AIR, R, SUTHERLAND,
    T_REF, WALL_TEMPERATURES,
)

# Counts are upstream axial cells, cone axial cells, radial cells.
GRIDS = {
    "smoke": (12, 48, 55),
    "coarse": (28, 112, 80),
    "medium": (42, 168, 120),
    "fine": (63, 252, 180),
}
UPSTREAM = 0.022
R_FAR = 0.057
RADIAL_STRETCH = 7.6


def radial_fraction(nr):
    return np.sinh(RADIAL_STRETCH * np.linspace(0, 1, nr + 1)) / np.sinh(RADIAL_STRETCH)


def write_mesh(path, nup, nwall, nr, *, extension=0.0):
    before = -UPSTREAM * (1 - np.arange(nup) / nup)**1.4
    after = LENGTH * (np.arange(nwall + 1) / nwall)**1.4
    if extension > 0:
        added_cells = ceil(extension / (after[-1] - after[-2]))
        after = np.r_[after, LENGTH + np.linspace(extension / added_cells, extension, added_cells)]
    x = np.r_[before, after]
    body = np.maximum(x, 0) * tan(ANGLE)
    layers = radial_fraction(nr)
    coordinates = body[:, None] + (R_FAR - body[:, None]) * layers
    stride = nr + 1
    nx = x.size - 1
    if np.any(np.diff(x) <= 0) or np.any(np.diff(coordinates, axis=1) <= 0):
        raise ValueError("Nonpositive quadrilateral area")
    axis = [(i * stride, (i + 1) * stride) for i in range(nup)]
    wall = [(i * stride, (i + 1) * stride) for i in range(nup, nx)]
    inlet = [(j + 1, j) for j in range(nr)]
    outlet = [(nx * stride + j, nx * stride + j + 1) for j in range(nr)]
    farfield = [((i + 1) * stride + nr, i * stride + nr) for i in range(nx)]

    with path.open("w", encoding="ascii") as out:
        out.write(f"NDIME= 2\nNELEM= {nx * nr}\n")
        for i in range(nx):
            for j in range(nr):
                node = i * stride + j
                out.write(f"9 {node} {node + stride} {node + stride + 1} {node + 1} {i * nr + j}\n")
        out.write(f"NPOIN= {(nx + 1) * stride}\n")
        for i, axial in enumerate(x):
            for j, radius in enumerate(coordinates[i]):
                out.write(f"{axial:.13e} {radius:.13e} {i * stride + j}\n")
        out.write("NMARK= 5\n")
        for tag, segments in zip(
            ("axis", "wall", "inlet", "outlet", "farfield"),
            (axis, wall, inlet, outlet, farfield), strict=True,
        ):
            out.write(f"MARKER_TAG= {tag}\nMARKER_ELEMS= {len(segments)}\n")
            out.writelines(f"3 {a} {b}\n" for a, b in segments)
    return {
        "cells": nx * nr, "points": (nx + 1) * stride,
        "first_normal_m_at_half_length": float((R_FAR - LENGTH / 2 * tan(ANGLE)) * layers[1] * np.cos(ANGLE)),
    }


def config_text(wall_temperature, steps, restart, first_order, cfl, linear_iterations=7,
                *, flow=BASELINE, surface_interval=1000000, density_target=-11):
    if wall_temperature is None:
        wall_boundary = "MARKER_HEATFLUX= (wall, 0.0)"
    else:
        wall_boundary = f"MARKER_ISOTHERMAL= (wall, {wall_temperature})"
    # Dimensional input and output are deliberate, including the heat flux.
    return f"""% SU2 8.4.0 | Smooth sharp 5-degree straight circular cone
SOLVER= NAVIER_STOKES
KIND_TURB_MODEL= NONE
MATH_PROBLEM= DIRECT
AXISYMMETRIC= YES
TIME_DOMAIN= NO
RESTART_SOL= {"YES" if restart else "NO"}
MACH_NUMBER= {flow.mach}
AOA= 0.0
SIDESLIP_ANGLE= 0.0
INIT_OPTION= TD_CONDITIONS
FREESTREAM_OPTION= TEMPERATURE_FS
FREESTREAM_TEMPERATURE= {flow.temperature:.14g}
FREESTREAM_PRESSURE= {flow.pressure:.14g}
REF_DIMENSIONALIZATION= DIMENSIONAL
SYSTEM_MEASUREMENTS= SI
FLUID_MODEL= STANDARD_AIR
GAMMA_VALUE= {GAMMA}
GAS_CONSTANT= {R}
VISCOSITY_MODEL= SUTHERLAND
MU_REF= {MU_REF}
MU_T_REF= {T_REF}
SUTHERLAND_CONSTANT= {SUTHERLAND}
CONDUCTIVITY_MODEL= CONSTANT_PRANDTL
PRANDTL_LAM= {PR_AIR}
{wall_boundary}
MARKER_SYM= (axis)
MARKER_SUPERSONIC_INLET= (inlet, {flow.temperature:.14g}, {flow.pressure:.14g}, {flow.speed:.14g}, 0.0, 0.0)
MARKER_FAR= (farfield)
MARKER_SUPERSONIC_OUTLET= (outlet)
MARKER_PLOTTING= (wall)
MARKER_MONITORING= (wall)
REF_AREA= 1.0
REF_LENGTH= {LENGTH}
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
NUM_METHOD_GRAD_RECON= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= {cfl}
CFL_ADAPT= NO
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ITER= {linear_iterations}
LINEAR_SOLVER_ERROR= 1E-3
CONV_NUM_METHOD_FLOW= HLLC
MUSCL_FLOW= {"NO" if first_order else "YES"}
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.08
TIME_DISCRE_FLOW= EULER_IMPLICIT
ITER= {steps}
CONV_FIELD= RMS_DENSITY
CONV_STARTITER= 50
CONV_RESIDUAL_MINVAL= {density_target}
MESH_FILENAME= mesh.su2
MESH_FORMAT= SU2
SOLUTION_FILENAME= restart_flow
RESTART_FILENAME= restart_flow
VOLUME_FILENAME= flow
SURFACE_FILENAME= surface_flow
CONV_FILENAME= {"history_first_order" if first_order else "history"}
TABULAR_FORMAT= CSV
OUTPUT_FILES= (RESTART, PARAVIEW, SURFACE_CSV)
OUTPUT_WRT_FREQ= (500, 1000000, {surface_interval})
WRT_SURFACE_OVERWRITE= {"NO" if surface_interval < 1000000 else "YES"}
SCREEN_WRT_FREQ_INNER= 100
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_MOMENTUM-X, RMS_MOMENTUM-Y, RMS_ENERGY)
HISTORY_OUTPUT= (ITER, RMS_RES)
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, SKIN_FRICTION-X, SKIN_FRICTION-Y, HEAT_FLUX)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--grid", choices=GRIDS, default="medium")
    parser.add_argument("--case", choices=WALL_TEMPERATURES, default="baseline")
    parser.add_argument("--startup", type=int, default=350)
    parser.add_argument("--iterations", type=int, default=3800)
    parser.add_argument("--cfl", type=float, default=8)
    parser.add_argument("--refine-iterations", type=int, default=3000)
    parser.add_argument("--refine-cfl", type=float, default=24)
    parser.add_argument("--check-iterations", type=int, default=2100)
    parser.add_argument("--check-cfl", type=float, default=64)
    args = parser.parse_args()
    if min(args.startup, args.iterations, args.refine_iterations, args.check_iterations) < 1 or not all(
        0 < cfl < np.inf for cfl in (args.cfl, args.refine_cfl, args.check_cfl)
    ):
        parser.error("positive iteration counts and CFL are required")
    args.directory.mkdir(parents=True, exist_ok=False)
    wall_temperature = WALL_TEMPERATURES[args.case]
    summary = write_mesh(args.directory / "mesh.su2", *GRIDS[args.grid])
    (args.directory / "startup.cfg").write_text(
        config_text(wall_temperature, args.startup, False, True, 4), encoding="ascii",
    )
    (args.directory / "case.cfg").write_text(
        config_text(wall_temperature, args.iterations, True, False, args.cfl), encoding="ascii",
    )
    (args.directory / "refine.cfg").write_text(
        config_text(wall_temperature, args.refine_iterations, True, False, args.refine_cfl),
        encoding="ascii",
    )
    (args.directory / "check.cfg").write_text(
        config_text(wall_temperature, args.check_iterations, True, False, args.check_cfl, 14),
        encoding="ascii",
    )
    (args.directory / "case.json").write_text(json.dumps({
        "case": args.case, "grid": args.grid, "wall_temperature": wall_temperature,
        "startup_limit": args.startup, "iteration_limit": args.iterations, "cfl": args.cfl,
        "refine_limit": args.refine_iterations, "refine_cfl": args.refine_cfl,
        "check_limit": args.check_iterations, "check_cfl": args.check_cfl,
        **summary,
    }, indent=2) + "\n", encoding="ascii")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
