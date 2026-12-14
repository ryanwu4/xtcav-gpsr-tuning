"""The 12-03 fit point's machine PVs, for slicebpm-runtime's `machine` command (Ryan 12-04 16:50: flag anything that
differs from the fit point; magnets, slow PVs and beam PVs; the re-anchor's rule; on demand).

The fit (D1203) takes L1, L2 and B5D36 from the machine and holds everything else at its fitted 12-03 state, so a
change in any other setting moves the machine off the fit point. Reference: the deploy's valid step records of 12-03
14:00-22:50 (the fit's session; stageG_d1203_targets.setup_warnings' reference), per PV the median over steps of each
step's value (magnets and slow PVs: one read before the capture; beam PVs: the capture's median), and the tolerance
max(0.1 % of it, its 5-95 % spread over steps). Sentinels (station off, no reading) are dropped, as there.

  (fit env, PYTHONPATH=src) python scripts/stageG_d1203_fit_point_pvs.py --out ../slicebpm-runtime/response/fit_point_pvs_D1203.json
  (fit env, PYTHONPATH=src) python scripts/stageG_d1203_fit_point_pvs.py --window RECORDS T0 T1 [--window-out FILE]
--out: write the reference. --window: the median of each PV over the valid step records of RECORDS in T0-T1 (HH:MM)
against the reference, by the same rule (e.g. tonight's return trial, before the slice-BPM block); printed, and
written to --window-out (the slicebpm-runtime test fixture was made this way from the 12-04 02:17 trial).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageG_d1203_targets import END, REC_1203, T0, _numeric, sec  # noqa: E402

GROUPS = ("magnets", "slow", "beam")


def window_values(rec, t0, t1):
    """Per PV and group, the values of each valid step record of rec in [t0, t1) (seconds of the day)."""
    vals, n = {}, 0
    for f in sorted(Path(rec).glob("step_*.json")):
        hms = f.stem.split("_")[1]
        t = 3600 * int(hms[:2]) + 60 * int(hms[2:4]) + int(hms[4:6])
        if not t0 <= t < t1:
            continue
        d = json.loads(f.read_text())
        if not d.get("valid"):
            continue
        n += 1
        for g in GROUPS:
            for k, v in _numeric(d, (g,)).items():
                vals.setdefault(k.split(":", 1)[1], (g, []))[1].append(v)
    return vals, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the reference here")
    ap.add_argument("--window", nargs=3, metavar=("RECORDS", "T0", "T1"))
    ap.add_argument("--window-out")
    a = ap.parse_args()
    vals, n = window_values(REC_1203, sec(T0), sec(END))
    pvs = {}
    for k, (g, v) in sorted(vals.items()):
        r = np.asarray(v)
        m, spread = float(np.median(r)), float(np.percentile(r, 95) - np.percentile(r, 5))
        pvs[k] = {"group": g, "median": m, "tol": max(1e-3 * abs(m), spread, 1e-9), "n": len(v)}
    out = {"schema": "fit_point_pvs/1", "fit": "D1203 (energy-budget L2 fit of 12-03)",
           "records": f"{REC_1203.name} {T0}-{END}, valid steps", "n_steps": n,
           "rule": "flag when |value - median| > tol = max(0.1 % of the median, its 5-95 % spread over steps); "
                   "sentinels (<= -9999, -800) are no reading",
           "made_by": "xtcav-gpsr-tuning scripts/stageG_d1203_fit_point_pvs.py", "pvs": pvs}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"reference: {len(pvs)} PVs ({', '.join(f'{g} {sum(p['group'] == g for p in pvs.values())}' for g in GROUPS)}) "
          f"from {n} steps")
    if a.window:
        new, nw = window_values(a.window[0], sec(a.window[1]), sec(a.window[2]))
        med = {k: float(np.median(v)) for k, (_, v) in new.items()}
        print(f"window {a.window[1]}-{a.window[2]}: {nw} valid steps")
        for k in sorted(set(med) | set(pvs)):
            p = pvs.get(k)
            if p is None or k not in med or abs(med[k] - p["median"]) > p["tol"]:
                print(f"  {k:32s} now {med.get(k, float('nan')):+.6g}  12-03 {p['median'] if p else float('nan'):+.6g}"
                      f"  tol {p['tol'] if p else float('nan'):.3g}")
        if a.window_out:
            Path(a.window_out).write_text(json.dumps({"records": f"{Path(a.window[0]).name} {a.window[1]}-{a.window[2]}",
                                                      "n_steps": nw, "values": med}, indent=1) + "\n")


if __name__ == "__main__":
    main()
