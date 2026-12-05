# ME 662: laminar boundary layer over a straight cone

Numerical source code and selected data for a sharp 5-degree straight circular cone near Mach 6. The project compares a compressible similarity model, a first-order transverse-curvature correction, SU2 wall loads and published NASA wall-temperature measurements.

[CFD setup and run guide](cfd/README.md) · [Numerical check results](verification.txt) · [NASA digitization guide](data/digitization/README.md)

## Contents

| Path | Purpose |
| --- | --- |
| `solver/` | Taylor–Maccoll outer flow, compressible similarity solution, curvature perturbation, edge sampling and mesh/configuration generation |
| `verify.py` | Recompute reduced-model predictions and compare them with archived station values |
| `figures.py` | Generate the fixed-temperature and adiabatic comparison plots in `figures/` |
| `digitize_nasa.py` and `data/digitization/` | Reproduce the image calibration and five NASA temperature readings |
| `data/` | Selected CFD station/profile data, numerical checks and digitized experimental values |
| `cfd/` | Selected original inputs, mesh generation and portable fresh-run instructions for SU2 |
| `verification.txt` | Checks executed after relocating the public code and data |

## Reproduce the numerical calculations

Python 3.12 was used for the recorded checks. From the repository root:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python verify.py
python figures.py
python digitize_nasa.py
```

`requirements-tested.txt` records the tested package versions. Default verification uses the included station data and does not require SU2 or a private repository. It recomputes the similarity and curvature solutions; it does not rerun the original Navier–Stokes simulations. Generated comparison plots are ignored by Git.

## CFD reproduction scope

The two main cases are a 298 K isothermal wall at Mach 6 and a nominally adiabatic wall under the NASA Mach 5.91 tunnel conditions. The [CFD guide](cfd/README.md) describes the gas model, grids and fresh-run procedure. SU2 8.4.0 is the version used for the archived simulations.

The public package preserves selected station results rather than all original volume fields, restarts and intermediate iterations. It includes fresh-run inputs for the nominal setups; these do not recreate every historical mapped-restart step. Regenerated CFD results should be assessed for convergence and grid/outlet sensitivity. The optional `--fixed-field` and `--adiabatic-field` arguments in `verify.py` apply to the exact original fields and check their recorded SHA-256 hashes; they are not a check for arbitrary new runs.

## Data sources

Experimental readings are from Blanchard and Selby, NASA CR-198287 (1996), Fig. 4.1. The retained raster, calibration and readout estimates are documented in the [digitization guide](data/digitization/README.md). The [CFD provenance record](cfd/provenance.json) identifies the archived inputs and generated meshes.

The SU2 solver is an external dependency and is not distributed here.
