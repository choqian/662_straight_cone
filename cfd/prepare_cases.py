"""Generate portable SU2 inputs for the nominal straight-cone cases.

This is a fresh-run recipe, not a reconstruction of the archived restart history.
The geometry and configuration writers are shared with solver/prepare.py.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solver"))
from physics import BASELINE, Freestream, LENGTH
from prepare import GRIDS, config_text, write_mesh


def generate(directory, case, grid, length_in, *, startup=350, main=5000,
             refine=4000, check=4000, continuations=2, continuation_steps=1000):
    if length_in not in (6, 8):
        raise ValueError("Only the 6 in and 8 in domains are supported")
    if min(startup, main, refine, check, continuation_steps) < 1 or continuations < 0:
        raise ValueError("Iteration limits must be positive and continuations nonnegative")
    flow = BASELINE if case == "isothermal" else Freestream(5.91, 450.0, 130 * 6894.757293168)
    wall = 298.0 if case == "isothermal" else None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    mesh = directory / "mesh.su2"
    summary = write_mesh(mesh, *GRIDS[grid], extension=max(0.0, length_in * 0.0254 - LENGTH))
    stages = [
        ("startup", startup, False, True, 4, 7),
        ("main", main, True, False, 8, 7),
        ("refine", refine, True, False, 24, 7),
        ("check", check, True, False, 64, 14),
    ]
    stages += [(f"continue_{i+1}", continuation_steps, True, False, 64, 14)
               for i in range(continuations)]
    for name, steps, restart, first_order, cfl, linear in stages:
        content = config_text(wall, steps, restart, first_order, cfl, linear, flow=flow)
        # Retain a separate residual history for every stage.
        old = "history_first_order" if first_order else "history"
        content = content.replace(f"CONV_FILENAME= {old}\n", f"CONV_FILENAME= history_{name}\n")
        (directory / f"{name}.cfg").write_text(content, encoding="ascii")
    metadata = {
        "case": case, "grid": grid, "wall_temperature_K": wall,
        "cone_length_in": length_in, "reference_length_m": LENGTH,
        "freestream": asdict(flow), "stages": [s[0] for s in stages],
        "recipe": "fresh freestream initialization with staged CFL; not archived restart replay",
        "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(), **summary,
    }
    (directory / "case.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory; existing directories are refused")
    parser.add_argument("--case", choices=("isothermal", "adiabatic"), required=True)
    parser.add_argument("--grid", choices=GRIDS, default="fine")
    parser.add_argument("--length-in", type=int, choices=(6, 8), default=6)
    parser.add_argument("--startup", type=int, default=350)
    parser.add_argument("--main", type=int, default=5000)
    parser.add_argument("--refine", type=int, default=4000)
    parser.add_argument("--check", type=int, default=4000)
    parser.add_argument("--continuations", type=int, default=2)
    parser.add_argument("--continuation-steps", type=int, default=1000)
    args = parser.parse_args()
    values = vars(args)
    print(json.dumps(generate(**values), indent=2))


if __name__ == "__main__":
    main()
