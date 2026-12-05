"""Recalculate both boundary conditions and the local-edge and curvature tests."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "solver"))
from physics import BASELINE, ANGLE, LENGTH, PR_AIR, Freestream, conical_edge
from similarity import solve, verify
from transverse_curvature import perturbation, wall_correction, crocco_check
from edge_sampling import ConicalField, FlowField, edge_state, station_edges

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixed-field", type=Path)
parser.add_argument("--adiabatic-field", type=Path)
args = parser.parse_args()
nasa_flow = Freestream(5.91, 450., 130 * 6894.757293168)
data = ROOT / "data"
iso = pd.read_csv(data / "isothermal_wall_loads.csv").query("run=='presentation' and method=='1.50_delta99'")
adi = pd.read_csv(data / "adiabatic_edges_and_wall_temperature.csv").query("run=='fine_8in'").copy()
curv = pd.read_csv(data / "adiabatic_curvature_diagnostic.csv").query("run=='fine_8in'").set_index("station")
nasa = pd.read_csv(data / "nasa_stations.csv")
pdig = pd.read_csv(data / "nasa_digitization.csv")
np.testing.assert_allclose(pdig.T_exp_K.round(2), nasa.NASA_figure_K, atol=1e-10)
np.testing.assert_allclose(pdig.x_in.round(4), nasa.x_in, atol=1e-10)

def check(a, b, tol=2e-6):
    np.testing.assert_allclose(a, b, atol=tol, rtol=1e-10)

def local(row, prefix):
    return edge_state(row[prefix+"_T_K"], row[prefix+"_p_Pa"], row[prefix+"_Ut_m_s"], 0.)

for path, expected, flow, sub in [
    (args.fixed_field, "415bb0cd96f6017e8dfa3262c539c1c68cc4219045feb351a02ec30fc583461b", BASELINE, iso),
    (args.adiabatic_field, "ef0aee0ff189705bc68b641c13e87e49137c814cf1f5861818add5869b7109d1", nasa_flow, adi)
]:
    if path is None:
        continue
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    field = FlowField(path, "fine", flow)
    tm = ConicalField(flow)
    for _, rows in sub.groupby("x_wall_m"):
        first = rows.iloc[0]
        x = first.x_over_L * LENGTH if flow is BASELINE else first.x_in * 0.0254
        samples, _ = station_edges(field, tm, x)
        tw, tau, q = field.wall_quantities(x)
        for _, row in rows.iterrows():
            p = next(v for v in samples if v["method"] == row.method)
            check(p["CFD"].T, row.CFD_sample_T_K)
            check(p["CFD"].U, row.CFD_sample_Ut_m_s)
            check(p["CFD"].p, row.CFD_sample_p_Pa)
            if flow is BASELINE:
                check(tau, row.CFD_wall_tau_Pa)
                check(q, row.CFD_wall_q_W_m2)
            else:
                check(tw, row.CFD_wall_K)
                check(q, 0.)
    print("Raw field and archived station samples agree:", path.name, expected[:12], flush=True)

crossed = {}
for label, flow in [("A", BASELINE), ("B", nasa_flow)]:
    edge = conical_edge(flow)
    s = LENGTH / (2*np.cos(ANGLE))
    fixed = solve(edge, 298., PR_AIR)
    ad = solve(edge, None, PR_AIR)
    crossed[label] = dict(Te=edge.T, Ue=edge.U, pe=edge.p, Tinf=flow.temperature,
                          pinf=flow.pressure, Taw=ad.wall_temperature,
                          recovery_factor=(ad.wall_temperature-edge.T)/(flow.total_temperature-edge.T),
                          q298=fixed.station(s)["q_W_m2"], tau298=fixed.station(s)["tau_Pa"])
    check(ad.station(s)["q_W_m2"], 0.)
print("Crossed boundary conditions at mid-length:", json.dumps(crossed, indent=2), flush=True)
# The perfect-gas shock angle depends on Mach number, gamma and cone angle.
# The reservoir temperature and pressure cancel in the normalized polar equations.
published_angle = conical_edge(Freestream(6.5, 430., 300_000.), np.deg2rad(11.38)).shock_deg
print(f"Journal shock-angle comparison (zero incidence): calculated {published_angle:.5f} deg, Table 2 experiment 15.2 deg")
assert round(published_angle, 1) == 15.2
mach_sweep = []
for mach in [5.91*(1-.014), 5.91, 5.91*(1+.014)]:
    state = conical_edge(Freestream(mach, nasa_flow.total_temperature, nasa_flow.total_pressure))
    mach_sweep.append(solve(state, None, PR_AIR).wall_temperature)
print("Tunnel Mach sensitivity at fixed reservoir state, low / nominal / high (K):", mach_sweep)
check(max(mach_sweep)-min(mach_sweep), .43128, tol=.00001)
temperature_sweep = []
for temperature in [450.-3.*5./9., 450., 450.+3.*5./9.]:
    flow = Freestream(nasa_flow.mach, temperature, nasa_flow.total_pressure)
    temperature_sweep.append(solve(conical_edge(flow), None, PR_AIR).wall_temperature)
print("Tunnel total-temperature sensitivity (810 +/- 3 deg R), low / nominal / high wall temperatures (K):", temperature_sweep)
check(temperature_sweep, [388.3042, 389.7389, 391.1736], tol=.0001)
check(temperature_sweep[1], crossed["B"]["Taw"])
edge_A = conical_edge(BASELINE)
print("Blasius and Crocco", verify(edge_A), "first-order Crocco", crocco_check(edge_A), flush=True)
for _, row in iso.iterrows():
    base = solve(edge_A, 298., PR_AIR).station(row.s_m)
    trial = solve(local(row, "CFD_sample"), 298., PR_AIR)
    edge_only = trial.station(row.s_m)
    delta = wall_correction(trial, row.s_m, perturbation(trial))
    for quantity, suffix in [("tau","Pa"), ("q","W_m2")]:
        key = f"{quantity}_{suffix}"
        corrected = edge_only[key] + delta["delta_"+key]
        obs = row["CFD_wall_"+key]
        check(base[key], row["TM_wall_"+key])
        check(edge_only[key], row["CFD_sample_"+key])
        check(corrected, row["CFD_sample_plus_curvature_"+key])
        reduction = 100*(1-abs(obs-edge_only[key])/abs(obs-base[key]))
        check(reduction, row[quantity+"_edge_gap_reduction_pct_of_original"])
        print(f"x/L {row.x_over_L:.2f} {quantity}: gap reduction {reduction:.3f}% ; corrected minus CFD {corrected-obs:+.4f} {suffix}")
for _, row in adi.iterrows():
    cs = solve(local(row, "CFD_sample"), None, PR_AIR)
    ts = solve(local(row, "TM_sample"), None, PR_AIR)
    check(ts.wall_temperature, row.TM_sample_recovery_K)
    check(cs.wall_temperature, row.CFD_sample_recovery_K)
    if row.method == "1.50_delta99":
        corrected = cs.wall_temperature + wall_correction(cs, row.s_m, perturbation(cs, adiabatic=True))["delta_Twall_K"]
        check(corrected, curv.loc[row.station, "CFD_sample_plus_curvature_K"])
        check(row.CFD_wall_K, nasa.loc[nasa.station==row.station, "CFD_fine_8in_K"].iloc[0])
for method, rows in adi.groupby("method", sort=False):
    d = rows.sort_values("station").CFD_sample_recovery_K
    print(f"{method} station 5 minus 1, local-edge prediction {d.iloc[-1]-d.iloc[0]:+.5f} K")
for label, values in [("NASA",nasa.NASA_figure_K),("SU2",nasa.CFD_fine_8in_K),("first-order curvature",curv.CFD_sample_plus_curvature_K)]:
    print(f"{label} station 4 and 5 relative to 1: {values.iloc[3]-values.iloc[0]:+.5f}, {values.iloc[4]-values.iloc[0]:+.5f} K")
print("All selected station and limiting-case checks passed.")
