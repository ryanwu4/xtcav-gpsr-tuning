"""Scaling study on the stage-1 rows (Ryan 11-11): error of the stage-1 surrogates against the number of training
rows (whole injector points sampled: 1/8, 1/4, 1/2, all), and what a power law says about more rows.

  python scripts/stageG_stage1_scaling.py [--ckpt best]
-> results/stageG/stage1/scaling.txt, scaling.json, stage1_scaling.png   (works with the models scored so far)

Inputs: results/stageG/stage1/surrogate/<tag>[_best].json (stageG_stage1_surrogate_score.py: held-out injector
points and the E331 steps) and <tag>[_best]_images.json (stageG_stage1_surrogate_images.py). Per quantity the
exponent b of error = a * rows^-b from a straight-line fit in log-log (needs >= 3 sizes) and the rows that law needs
for a target; with four sizes over one decade this cannot tell a floor from a slow power law, so the exponent of
the last doubling alone is listed beside it. The tree stand-in's curve (evaluation.json) is drawn for comparison.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

XG = Path(__file__).resolve().parents[1]
OUT = XG / "results" / "stageG" / "stage1"
TAGS = ["eighth", "quarter", "half", "full"]
INK, MUTED, FAINT, GRID, BLUE, ORANGE = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1", "#2a78d6", "#eb6834"
# (label, set, getter, unit, target for the "rows needed" column)
Q = [("spacing, held-out injector points", "holdout", lambda s: s["bunch_spacing"]["rms"], "um", 5.0),
     ("spacing, E331 steps", "e331", lambda s: s["bunch_spacing"]["rms"], "um", 5.0),
     ("drive bunch length", "holdout", lambda s: 100 * s["drive_sigma_z"]["rel_rms"], "%", 10.0),
     ("witness bunch length", "holdout", lambda s: 100 * s["witness_sigma_z"]["rel_rms"], "%", 10.0),
     ("drive energy spread", "holdout", lambda s: 100 * s["drive_energy_spread"]["rel_rms"], "%", 10.0),
     ("drive-witness x offset", "holdout", lambda s: s["x_offset"]["rms"], "um", 50.0),
     ("drive-witness x angle offset", "holdout", lambda s: s["xp_offset"]["rms"], "urad", 20.0),
     ("drive-witness x offset, E331 steps", "e331", lambda s: s["x_offset"]["rms"], "um", 50.0),
     ("drive x size", "holdout", lambda s: 100 * s["drive_sigma_x"]["rel_rms"], "%", 20.0),
     ("witness x size", "holdout", lambda s: 100 * s["witness_sigma_x"]["rel_rms"], "%", 20.0),
     ("drive y size", "holdout", lambda s: 100 * s["drive_sigma_y"]["rel_rms"], "%", 20.0),
     ("drive x emittance (90 % core)", "holdout", lambda s: 100 * s["drive_core_emit_x"]["rel_rms"], "%", 20.0),
     ("witness x emittance (90 % core)", "holdout", lambda s: 100 * s["witness_core_emit_x"]["rel_rms"], "%", 20.0),
     ("drive y emittance (90 % core)", "holdout", lambda s: 100 * s["drive_core_emit_y"]["rel_rms"], "%", 20.0),
     ("witness y emittance (90 % core)", "holdout", lambda s: 100 * s["witness_core_emit_y"]["rel_rms"], "%", 20.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", choices=["final", "best"], default="final", help="averaged final weights or the best-validation checkpoint")
    a = ap.parse_args()
    suf = "_best" if a.ckpt == "best" else ""
    S, I = {}, {}
    for t in TAGS:
        f, g = OUT / "surrogate" / f"{t}{suf}.json", OUT / "surrogate" / f"{t}{suf}_images.json"
        if f.exists(): S[t] = json.loads(f.read_text())
        if g.exists(): I[t] = json.loads(g.read_text())["summary"]
    tags = [t for t in TAGS if t in S]
    n = np.array([S[t]["n_train_rows"] for t in tags], float)
    L = [f"Stage-1 surrogates ({'best-validation checkpoint' if suf else 'averaged final weights'}): error on unseen rows against training rows "
         f"({', '.join(f'{t} {int(v)}' for t, v in zip(tags, n))})"]
    res = {"rows": n.tolist(), "tags": tags, "quantities": {}}

    def law(y, target):
        out = {"values": [float(v) for v in y]}
        if len(y) >= 3:
            b, la = np.polyfit(np.log(n), np.log(y), 1)
            out.update(exponent=float(-b), rows_for_target=float(np.exp((np.log(target) - la) / b)) if b < -0.02 else None, x4=float(np.exp(la) * (4 * n[-1]) ** b),
                       x10=float(np.exp(la) * (10 * n[-1]) ** b))
        if len(y) >= 2:
            out["last_doubling_exponent"] = float(-np.log(y[-1] / y[-2]) / np.log(n[-1] / n[-2]))
        return out

    for label, st, get, unit, target in Q:
        y = np.array([get(S[t]["sets"][st]) for t in tags]); r = law(y, target); res["quantities"][label] = {**r, "unit": unit, "target": target}
        line = f"  {label:36s} " + " / ".join(f"{v:.0f}" if unit == "%" else f"{v:.1f}" for v in y) + f" {unit}"
        if "exponent" in r:
            need = r["rows_for_target"]
            line += (f" | exponent {r['exponent']:.2f} (last doubling {r['last_doubling_exponent']:.2f}) | x4 rows -> {r['x4']:.1f}, x10 -> {r['x10']:.1f} {unit}"
                     f" | {target:g} {unit} at " + (f"{need:,.0f} rows" if need and need < 1e8 else "no reachable size"))
        L.append(line)
    RANK = [("spacing", "bunch_spacing"), ("x offset between bunches", "x_offset"), ("x angle offset", "xp_offset"), ("y offset between bunches", "y_offset"),
            ("drive bunch length", "drive_sigma_z"), ("witness bunch length", "witness_sigma_z"), ("drive x size", "drive_sigma_x"), ("witness x size", "witness_sigma_x"),
            ("drive y size", "drive_sigma_y"), ("witness y size", "witness_sigma_y"), ("drive x core emittance", "drive_core_emit_x"), ("witness x core emittance", "witness_core_emit_x")]
    if "spearman" in S[tags[0]]["sets"]["holdout"]["bunch_spacing"]:
        L.append(f"Ranking (beams compared at {S[tags[0]].get('plane', 'MFFF')}): rank correlation of prediction and Bmad over the held-out rows | share of row pairs ordered as Bmad orders them"
                 " | on the E331 steps, the median rank correlation along each L2 scan")
        res["ranking"] = {}
        for label, key in RANK:
            sp = [S[t]["sets"]["holdout"][key]["spearman"] for t in tags]; po = [S[t]["sets"]["holdout"][key]["pair_order"] for t in tags]
            sc = [S[t]["sets"]["e331"][key]["scan_spearman"] for t in tags]
            res["ranking"][label] = {"spearman": sp, "pair_order": po, "scan_spearman_e331": sc}
            L.append(f"  {label:26s} " + " / ".join(f"{v:.2f}" for v in sp) + " | " + " / ".join(f"{100 * v:.0f} %" for v in po) + " | " + " / ".join(f"{v:.2f}" for v in sc))
    if I:
        ti = [t for t in tags if t in I]; ni = np.array([S[t]["n_train_rows"] for t in ti], float)
        y = np.array([I[t]["tv_sur_bmad"] for t in ti]); n_keep, n = n, ni; r = law(y, 0.3); n = n_keep
        res["quantities"]["image error against Bmad, E331 steps"] = {**r, "unit": "TV", "target": 0.3, "floor": [I[t]["tv_floor"] for t in ti]}
        line = "  image error against Bmad, E331 steps  " + " / ".join(f"{v:.2f}" for v in y) + f" (sampling floor {np.median([I[t]['tv_floor'] for t in ti]):.2f}; Bmad against the measurement {I[ti[-1]]['tv_bmad_real']:.2f})"
        if "exponent" in r:
            line += f" | exponent {r['exponent']:.2f} (last doubling {r['last_doubling_exponent']:.2f}) | x4 rows -> {r['x4']:.2f}, x10 -> {r['x10']:.2f}"
        L.append(line)
        L.append("  image x rms, surrogate / Bmad (whole, witness band, drive band): " + " ; ".join(
            f"{I[t]['xrms_sur_over_bmad']:.2f}, {I[t]['band_xrms_sur_over_bmad'][0]:.2f}, {I[t]['band_xrms_sur_over_bmad'][1]:.2f}" for t in ti)
            + " | separation error rms um: " + " / ".join(f"{I[t]['sep_err_um_rms']:.0f}" for t in ti))
    L[0] += f"; beams compared at {S[tags[0]].get('plane', 'MFFF')}"
    (OUT / f"scaling{suf}.txt").write_text("\n".join(L) + "\n"); (OUT / f"scaling{suf}.json").write_text(json.dumps(res, indent=1)); print("\n".join(L))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")

    def curve(axis, label, color, dy=0):
        y = res["quantities"][label]["values"]
        axis.plot(n, y, color=color, lw=2, marker="o", ms=6)
        axis.annotate(label.replace(" (90 % core)", "").replace(", held-out injector points", ", held-out points"), (n[-1], y[-1]), xytext=(8, dy), textcoords="offset points", color=color, fontsize=9, va="center", annotation_clip=False)

    curve(ax[0], "spacing, held-out injector points", INK); curve(ax[0], "spacing, E331 steps", BLUE)
    ev = OUT / "evaluation.json"
    if ev.exists():
        e = json.loads(ev.read_text()); ax[0].plot(e["sizes"], [c[0] for c in e["curve"]["spacing"]], color=FAINT, lw=2, marker="o", ms=5)
        ax[0].annotate("tree stand-in", (e["sizes"][-1], e["curve"]["spacing"][-1][0]), xytext=(8, 0), textcoords="offset points", color=MUTED, fontsize=9, va="center", annotation_clip=False)
    ax[0].set_ylabel("spacing error on unseen rows (µm rms)"); ax[0].set_title("Drive-witness spacing", loc="left", fontweight="bold", color=INK, fontsize=11)
    for lab, c, dy in (("drive bunch length", INK, 6), ("witness bunch length", MUTED, -6), ("drive energy spread", BLUE, 0)): curve(ax[1], lab, c, dy)
    ax[1].set_ylabel("relative error on unseen rows (%)"); ax[1].set_title("Longitudinal shape", loc="left", fontweight="bold", color=INK, fontsize=11)
    for lab, c, dy in (("drive x size", INK, 0), ("drive x emittance (90 % core)", BLUE, 0), ("witness x emittance (90 % core)", ORANGE, 0), ("drive-witness x offset", MUTED, 0)): curve(ax[2], lab, c, dy)
    ax[2].set_ylabel("error on unseen rows (%; offset in µm)"); ax[2].set_title("Transverse", loc="left", fontweight="bold", color=INK, fontsize=11)
    for axis in ax:
        axis.set_xscale("log"); axis.set_yscale("log"); axis.set_xlabel("training rows"); axis.set_xticks(n); axis.set_xticklabels([f"{int(v):,}" for v in n]); axis.minorticks_off()
        axis.set_xlim(n[0] * 0.85, n[-1] * 4.5); axis.yaxis.grid(True, color=GRID, which="both"); axis.set_axisbelow(True)
        lo_, hi_ = axis.get_ylim(); ticks = [v for v in (5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000) if lo_ <= v <= hi_]
        axis.set_yticks(ticks); axis.set_yticklabels([str(v) for v in ticks]); axis.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.savefig(OUT / f"stage1_scaling{suf}.png", dpi=150, bbox_inches="tight", facecolor="white"); print(OUT / f"stage1_scaling{suf}.png")


if __name__ == "__main__":
    main()
