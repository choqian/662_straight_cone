# CFD inputs and fresh-run recipe

These scripts generate SU2 8.4.0 inputs for the nominal straight-cone configurations documented below. The mesh and configuration writers are in [`../solver/prepare.py`](../solver/prepare.py); gas properties are in [`../solver/physics.py`](../solver/physics.py).

| Case | Freestream reservoir inputs | Wall condition | Domains |
|---|---|---|---|
| Isothermal (A) | Mach 6.00, 430 K, 300 kPa | 298 K | 6 in |
| Adiabatic (B) | Mach 5.91, 450 K, 130 psi = 896318.448 Pa | Zero heat flux | 6 in and 8 in |

The 8 in case extends the same straight surface; the nominal reference length remains 6 in. All lengths and pressures in the generated SU2 files use SI units.

## Generate inputs

From the repository root, after installing the Python requirements:

```sh
python cfd/prepare_cases.py runs/isothermal-fine --case isothermal --grid fine
python cfd/prepare_cases.py runs/adiabatic-fine-8in --case adiabatic --grid fine --length-in 8
```

Use `--grid medium --length-in 6`, `--grid medium --length-in 8`, or `--grid fine --length-in 6` for the other adiabatic grid/outlet checks. `--grid coarse` is also available for the fixed-temperature grid comparison. Each output directory must be new. Large mesh files are generated locally, rather than stored in the repository.

| Grid | 6 in cells | 8 in cells |
|---|---:|---:|
| Coarse | 11,200 | Not used in the selected cases |
| Medium | 25,200 | 30,120 |
| Fine | 56,700 | 67,680 |

The default fresh-run sequence is 350 first-order iterations at CFL 4, 5,000 second-order iterations at CFL 8, 4,000 at CFL 24, 4,000 at CFL 64, and two 1,000-step continuations at CFL 64. These are iteration caps, not convergence guarantees. The CLI allows changing the caps and number of continuations. Each stage writes a separate residual history.

## Run and inspect

Use SU2 8.4.0 and an MPI launcher compatible with its build:

```sh
python cfd/run_case.py runs/isothermal-fine --ranks 4 --dry-run
python cfd/run_case.py runs/isothermal-fine --ranks 4
python cfd/sample_solution.py runs/isothermal-fine
```

Omit `--ranks 4` for a serial run. Use `--executable /path/to/SU2_CFD` if it is not on PATH. The runner refuses to overwrite an existing run's restart or stage logs. The sampling script works for both cases and writes wall temperature, shear, heat flux, thickness and local edge state at the archived stations. Positive heat flux is directed into the wall. Its post-shock sampling checks may fail when a field has not settled sufficiently.

Compare sampled values with [`../data/`](../data/) and inspect residual and wall-load changes. Process completion alone does not establish grid or iteration convergence. The archived runs reached iteration caps in several cases; selected numerical checks are included in `../data/`.

## Exact archive inputs and regenerated inputs

[`reference_inputs/isothermal_final.cfg`](reference_inputs/isothermal_final.cfg) and [`reference_inputs/isothermal_case.json`](reference_inputs/isothermal_case.json) are the exact archived inputs for the original fine-grid 298 K case. The final configuration describes a 1,000-step continuation with `RESTART_SOL=YES`; it requires the preceding restart and cannot start the archived trajectory on its own.

[`reference_inputs/adiabatic_fine_8in_generated.cfg`](reference_inputs/adiabatic_fine_8in_generated.cfg) is a newly generated representative second-order configuration for the NASA nominal flow. It records the public recipe, rather than an original NASA archive input. The original adiabatic fine-grid runs used mapped restarts, and their exact mapping/continuation sequence is not reconstructed here.

[`provenance.json`](provenance.json) records the source commit, original input blob hashes, original field hashes and generated mesh hashes. The fine 6 in generated mesh matches the archived mesh SHA-256 exactly. The two original raw CFD volumes and restart histories are not distributed in this compact source package. The standard `verify.py` verification reproduces the reduced-model calculations from archived station samples without those raw volumes. A fresh SU2 run supports independent assessment of the nominal setup; matching the original raw-field hashes or bitwise wall values is not expected.

## Checks performed for this public package

Seven grid/case combinations were generated and checked for the reported cell counts, positive quadrilateral areas, five boundary markers, domain endpoints, thermal conditions and freestream inputs. The exact archived Case A configuration blob and fine-mesh hash were checked. The staged runner's commands were checked with `--dry-run`. The sampling wrapper was checked against the original fixed-temperature volume and its archived station values. SU2 itself was not available in the packaging environment, so the new staged recipe was not solved or convergence-tested here. See [`validation.json`](validation.json) for the recorded grid checks.
