"""Compare sets of identified directions (scripts/stageG_e331_jacobian.py -> results/stageG/identifiability/
subspace_<tag>_cut<cut>.json) and say how much of a fit's movement away from its prior centres lies along them
(docs/stageG_log.md 11-19).

For each set: the number of directions, the relative singular values and the inputs with the largest share. Between
sets: the principal angles (0 deg = the same subspace). For each fit: its input pulls p [prior sigma] split into the part
inside the set's directions (V V^T p) and the rest, as a fraction of |p|^2 and per input for the largest pulls.

  python scripts/stageG_efb_directions_compare.py --sets E331_H_long_under_prior E331_H_long_limits_prior \\
      E331_H_long_limits_fitted --fits E331_H_long_limits E331_H_long_under [--cut 0.05] [--out FILE]
-> results/stageG/identifiability/directions_compare.txt (or --out)
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ID = REPO / "results" / "stageG" / "identifiability"


def fit_pulls(tag, names):
    f = min(json.loads((REPO / "results" / "stageE" / "fits" / f"{tag}.json").read_text())["fits"], key=lambda q: q["final_img_loss"])
    p, ff = f["pulls"]["E331"], f["ff"]["E331"]
    return np.array([ff[n[3:]]["pull"] if n.startswith("ff:") else p[n] for n in names], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--fits", nargs="*", default=[])
    ap.add_argument("--cut", default="0.05")
    ap.add_argument("--out", default="results/stageG/identifiability/directions_compare.txt")
    a = ap.parse_args()
    S = {t: json.loads((ID / f"subspace_{t}_cut{a.cut}.json").read_text()) for t in a.sets}
    names = S[a.sets[0]]["names"]
    assert all(s["names"] == names for s in S.values()), "the sets have different inputs"
    V = {t: np.array(s["directions"], float) for t, s in S.items()}
    L = [f"identified directions at the {a.cut} cut, {len(names)} inputs in prior-sigma units"]
    for t in a.sets:
        sv = np.array(S[t]["singular_values"], float)
        lev = np.sqrt(((V[t] * sv) ** 2).sum(1))
        top = np.argsort(-lev)[:10]
        L.append(f"{t}: {V[t].shape[1]} directions; relative singular values " + " ".join(f"{x:.3f}" for x in sv / sv[0]))
        L.append("   largest shares: " + ", ".join(f"{names[i]} {lev[i] / lev.max():.2f}" for i in top))
    L.append("")
    L.append("principal angles between the sets [deg] (as many as the smaller set has directions)")
    for i, t in enumerate(a.sets):
        for u in a.sets[i + 1:]:
            c = np.clip(np.linalg.svd(V[t].T @ V[u], compute_uv=False), -1, 1)
            L.append(f"   {t} | {u}: " + " ".join(f"{x:.0f}" for x in np.degrees(np.arccos(c))))
    for ft in a.fits:
        p = fit_pulls(ft, names)
        L.append("")
        L.append(f"fit {ft}: |pulls| = {np.linalg.norm(p):.2f} sigma (rms {np.sqrt(np.mean(p ** 2)):.2f}); share of |pulls|^2 inside each set, and the largest pulls split into inside / outside")
        big = np.argsort(-np.abs(p))[:10]
        for t in a.sets:
            pin = V[t] @ (V[t].T @ p)
            L.append(f"   {t}: {np.sum(pin ** 2) / np.sum(p ** 2):.2f} inside")
            L.append("      " + ", ".join(f"{names[i]} {p[i]:+.2f} = {pin[i]:+.2f} / {p[i] - pin[i]:+.2f}" for i in big))
    txt = "\n".join(L)
    print(txt)
    (REPO / a.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
