"""Run a freshly generated staged SU2 case; preserve stage histories and logs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--executable", default="SU2_CFD")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--launcher", default="mpirun")
    parser.add_argument("--dry-run", action="store_true", help="print commands without launching SU2")
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("--ranks must be positive")
    directory = args.directory.resolve(strict=True)
    manifest = json.loads((directory / "case.json").read_text())
    stages = manifest["stages"]
    if not stages or any(not isinstance(s, str) or not s.replace("_", "").isalnum() for s in stages):
        parser.error("Invalid stage names in case.json")
    for stage in stages:
        if not (directory / f"{stage}.cfg").is_file():
            parser.error(f"Missing configuration for {stage}")
    if not args.dry_run:
        if any(directory.glob("restart_flow*")) or any((directory / f"{s}.log").exists() for s in stages):
            parser.error("This runner starts fresh; generate a new directory for another run")
        resolved_executable = shutil.which(args.executable)
        if resolved_executable is None:
            parser.error(f"Executable not found: {args.executable}")
        args.executable = str(Path(resolved_executable).resolve())
        if args.ranks > 1:
            resolved_launcher = shutil.which(args.launcher)
            if resolved_launcher is None:
                parser.error(f"MPI launcher not found: {args.launcher}")
            args.launcher = str(Path(resolved_launcher).resolve())
    for stage in stages:
        command = [args.executable, f"{stage}.cfg"]
        if args.ranks > 1:
            command = [args.launcher, "-n", str(args.ranks)] + command
        print(f"{directory.name}: " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        with (directory / f"{stage}.log").open("x") as log:
            subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (directory / "restart_flow.dat").is_file():
            raise RuntimeError(f"Stage {stage} did not produce restart_flow.dat; inspect its log")
    if not args.dry_run:
        print("Stages finished. Inspect residual histories and wall-load stability before accepting the solution.")


if __name__ == "__main__":
    main()
