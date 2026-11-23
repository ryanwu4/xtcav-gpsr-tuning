"""Bmad scores of several probes side by side (score.json of stageF_score_bmad_probe.py; NAME or NAME:POINT, point "fit" by default): median image
distance of Bmad and of the surrogate against the measured images, of the surrogate against Bmad, and Bmad's bunch
separation over the measured one; over all rows and per run. With --common the rows are restricted to the (run, step,
TCAV sign) present in every probe named, so that a probe of every third step can be compared with a full one, and the
last column gives the paired difference of Bmad's image distance against the first probe (median and its bootstrap
68 % interval).

  python scripts/stageG_probe_compare.py s2e_efb_probe_E331_limits_psdl1_gain088 s2e_efb_probe_E331_joint_separate_every3 --common
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLS = ("tv_bmad_fit", "tv_cnf_fit", "tv_cnf_bmad_fit")


def rows(spec):
    name, _, point = spec.partition(":")
    d = json.loads((REPO / "data" / name / "score.json").read_text())
    return {(r["run"], r["step"], r["slot"]): r for r in d["rows"] if r.get("point", "fit") == (point or "fit") and r.get("tv_bmad_fit") is not None}


def med(rs, key):
    v = [r[key] for r in rs if r.get(key) is not None]
    return float(np.median(v)) if v else float("nan")


def sep(rs):
    v = [r["sep_bmad_fit"] / r["sep_meas_um"] for r in rs if r.get("sep_bmad_fit") and r.get("sep_meas_um")]
    return float(np.median(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--common", action="store_true")
    a = ap.parse_args()
    P = {n: rows(n) for n in a.probes}
    keys = set.intersection(*(set(p) for p in P.values())) if a.common else None
    rng = np.random.default_rng(0)
    print(f"{'probe':58s} {'rows':>4s} {'Bmad-meas':>9s} {'surr-meas':>9s} {'surr-Bmad':>9s} {'sep B/meas':>10s}  per run Bmad-meas" + ("   paired vs first" if a.common else ""))
    ref = P[a.probes[0]]
    for n, p in P.items():
        ks = sorted(k for k in p if keys is None or k in keys)
        rs = [p[k] for k in ks]
        runs = list(dict.fromkeys(k[0] for k in ks))
        per = " ".join(f"{run} {med([p[k] for k in ks if k[0] == run], 'tv_bmad_fit'):.3f}" for run in runs)
        pair = ""
        if a.common and n != a.probes[0]:
            d = np.array([p[k]["tv_bmad_fit"] - ref[k]["tv_bmad_fit"] for k in ks])
            b = np.median(d[rng.integers(0, len(d), (2000, len(d)))], axis=1)
            pair = f"   {np.median(d):+.3f} [{np.percentile(b, 16):+.3f}, {np.percentile(b, 84):+.3f}]"
        print(f"{n[-58:]:58s} {len(rs):4d} " + " ".join(f"{med(rs, c):9.3f}" for c in COLS) + f" {sep(rs):10.2f}  {per}{pair}")


if __name__ == "__main__":
    main()
