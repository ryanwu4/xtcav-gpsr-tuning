"""Stage G energy-reference test: paired comparison of an energy-feedback probe with its twin (same rows).

Per row and in medians: beam mean energy at the feedback points and BEGBC20 vs the lattice targets, section scale
factors, P0C after the feedback, held-field check, beam centroid x / energy spread at the BC20 sextupoles, bunch
lengths at the BLEN points, transmission; for a twin without the feedback but with the same treaty points
(--mode none validation) also a bit-identity check of the shared points against the original probe.

  python scripts/stageG_energyfb_compare.py s2e_efbval_cavity s2e_efbval_none [--original s2e_probe_E331_gs]
"""
import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
POINTS = ["BX0FBEG", "BC11CBEG", "ENDL2F", "BEGBC14_1", "ENDL3F_2", "BEGBC20"]
SEXT = ["S1EL#1", "S2EL#1", "S2ER#1", "S1ER#1"]


def rows(probe):
    out = {}
    for f in sorted((DATA / probe).glob("sample_*.json")):
        d = json.loads(f.read_text())
        if d.get("success"):
            out[d["idx"]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("twin")
    ap.add_argument("--original", default=None, help="the probe both were copied from (bit-identity of the twin)")
    a = ap.parse_args()
    A, B = rows(a.probe), rows(a.twin)
    common = sorted(set(A) & set(B))
    print(f"{a.probe}: {len(A)} ok rows; {a.twin}: {len(B)}; paired {len(common)}")
    if not common:
        return
    ex = A[common[0]].get("energy_feedback", {})
    targets = ex.get("targets_eV", {})
    print("energy feedback:", ex.get("mode"), {k: round(v / 1e6, 3) for k, v in targets.items()})
    for name, R in ((a.probe, A), (a.twin, B)):
        print(f"\n== {name}")
        for p in POINTS:
            e = [R[i]["specs"].get(p, {}).get("mean_energy_eV") for i in common]
            e = np.array([x for x in e if x is not None], float)
            if not len(e):
                continue
            t = targets.get(p)
            rel = f" vs target {100 * (np.median(e) - t) / t:+.3f} % (max |{100 * np.max(np.abs(e - t)) / t:.3f}| %)" if t else ""
            print(f"  {p:10s} beam {np.median(e) / 1e6:10.3f} MeV{rel}")
        for p in SEXT:
            x = np.array([R[i]["specs"].get(p, {}).get("mean_x_m", np.nan) for i in common], float)
            if np.isfinite(x).any():
                print(f"  {p:10s} centroid x {1e3 * np.nanmedian(x):+7.2f} mm (range {1e3 * np.nanmin(x):+.2f}..{1e3 * np.nanmax(x):+.2f})")
        for p in ("BL11356", "BL14888", "XTCAVF"):
            s = np.array([R[i]["specs"].get(p, {}).get("sigma_z_rms_total", np.nan) for i in common], float)
            tr = np.array([R[i]["specs"].get(p, {}).get("transmission_total", np.nan) for i in common], float)
            print(f"  {p:10s} sigma_z {1e6 * np.nanmedian(s):8.2f} um, transmission {np.nanmedian(tr):.4f}")
        efb = [R[i].get("energy_feedback") for i in common if R[i].get("energy_feedback")]
        if efb and efb[0].get("mode") == "cavity":
            for sec in ("L0B", "L1", "L2", "L3"):
                sc = [e["sections"][sec]["scale"] for e in efb]
                er = [e["sections"][sec]["rel_error_before"] for e in efb]
                print(f"  {sec}: scale {np.median(sc):.5f} ({min(sc):.5f}..{max(sc):.5f}); beam vs target before {100 * np.median(er):+.3f} %")
            for p, v in efb[0]["p0c_after_eV"].items():
                print(f"  P0C after at {p}: {v / 1e6:.3f} MeV ({100 * (v - targets[p]) / targets[p]:+.3f} % vs target)")
            fb, fa = efb[0]["field_check_before"], efb[0]["field_check_after"]
            print("  held fields (before -> after):", {k: (fb[k], fa[k]) for k in fb})
        print("  wall per row:", round(float(np.median([R[i]["wall_s"] for i in common])) / 60, 1), "min")
    if a.original:
        O = rows(a.original)
        same, diff = 0, []
        for i in common:
            for p, s in O[i]["specs"].items():
                t = B[i]["specs"].get(p)
                for k, v in s.items():
                    if isinstance(v, float) and t is not None and k in t:
                        if v == t[k] or (np.isnan(v) and np.isnan(t[k])):
                            same += 1
                        else:
                            diff.append((i, p, k, v, t[k]))
        print(f"\n{a.twin} vs {a.original} (shared points): {same} values identical, {len(diff)} differ",
              diff[:5] if diff else "")


if __name__ == "__main__":
    main()
