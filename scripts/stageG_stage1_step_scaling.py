"""Scaling in training steps (Ryan 11-12): how the stage-1 surrogate's validation loss terms fall with steps, from
the training logs, beside the old 22k-row MFFF model's; where each would level off.

  python scripts/stageG_stage1_step_scaling.py -> results/stageG/stage1/step_scaling.txt, stage1_step_scaling.png

New model = the full stage-1 model (0 - 18,500 steps) followed by its continuation (18,500 - 74,000; a warm
restart, so the learning rate jumps back up at 18,500). Terms (twobunch_cnf model._step, standardized units):
centroid = error of the sampled cloud's mean in all six coordinates; covariance = relative error of its covariance
entries; transverse emittance = |log10| error of the x and y emittances; spacing = validation spacing error in um.
Per term the validation value at a few step counts, the training value at the end (a gap = the rows are the limit,
no gap = still under-fitted), and the exponent of a power law in steps fitted over the continuation.
"""
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/trained")
OUT = XG / "results" / "stageG" / "stage1"
INK, MUTED, FAINT, GRID, BLUE, ORANGE = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1", "#2a78d6", "#eb6834"
TERMS = [("witness centroid", "mean_witness"), ("drive centroid", "mean_drive"), ("drive covariance", "cov_drive"), ("witness covariance", "cov_witness"),
         ("drive transverse emittance", "emit_drive"), ("witness transverse emittance", "emit_witness"), ("spacing [um]", "old_spacing_mae_um")]


def curve(runs, steps_per_epoch):
    """[(cumulative steps, {term: (train, val)})] per validated epoch, runs concatenated."""
    out, off = [], 0
    for run in runs:
        rows = []
        for f in sorted(glob.glob(str(TB / run / "csv" / "version_*" / "metrics.csv"))): rows += list(csv.DictReader(open(f)))
        by = {}
        for r in rows:
            e = int(r["epoch"]); d = by.setdefault(e, {})
            for _, k in TERMS:
                for pre in ("train", "val"):
                    v = r.get(f"{pre}_{k}")
                    if v: d.setdefault((pre, k), []).append(float(v))
        for e in sorted(by):
            if ("val", "mean_witness") in by[e]:
                out.append((off + (e + 1) * steps_per_epoch, {k: (np.mean(by[e].get(("train", k), [np.nan])), np.mean(by[e].get(("val", k), [np.nan]))) for _, k in TERMS}))
        off = out[-1][0]
    return out


def at(c, step, k, j, width=0.04):
    v = [d[k][j] for s, d in c if abs(s - step) <= width * step and np.isfinite(d[k][j])]
    return float(np.mean(v)) if v else float("nan")


def main():
    new = curve(["energyfb_stage1_mfff_full_2026-11-11", "energyfb_stage1_mfff_full_long_2026-11-11"], 37)
    old = curve(["xtcav24g_mfff_scratch200_2026-11-06"], 349)
    grid = [5000, 10000, 18500, 37000, 55000, 70000]
    L = [f"Validation loss terms against training steps (new model: 2,314 stage-1 rows, to {new[-1][0]:,} steps; old MFFF model: 22,334 rows, to {old[-1][0]:,} steps)"]
    for label, k in TERMS:
        s = np.array([st for st, _ in new]); v = np.array([d[k][1] for _, d in new]); m = (s > 26000) & np.isfinite(v)
        b = -np.polyfit(np.log(s[m]), np.log(v[m]), 1)[0] if m.sum() > 5 else float("nan")
        end = new[-1][0]; tr_end, va_end = at(new, end * 0.98, k, 0), at(new, end * 0.98, k, 1)
        L.append(f"  {label:28s} new: " + " / ".join(f"{at(new, g, k, 1):.2f}" for g in grid if g <= end) + f" at {', '.join(f'{g // 1000}k' for g in grid if g <= end)}"
                 f" | training value at the end {tr_end:.2f} (validation {va_end:.2f}) | exponent in steps {b:.2f} -> x2 steps: {va_end * 2 ** -b:.2f}, x4: {va_end * 4 ** -b:.2f}"
                 f" | old model: " + " / ".join(f"{at(old, g, k, 1):.2f}" for g in grid))
    (OUT / "step_scaling.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    sm = lambda v, w: np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    for axis, (label, k) in zip(ax, (TERMS[0], TERMS[2], TERMS[4])):
        for c, w, color, name in ((old, 5, FAINT, "old model, 22,334 rows"), (new, 25, INK, "new model, 2,314 rows")):
            s = np.array([st for st, _ in c]); axis.plot(s, sm(np.array([d[k][1] for _, d in c]), w), color=color, lw=2, label=name + ": validation")
            axis.plot(s, sm(np.array([d[k][0] for _, d in c]), w), color=color, lw=1.2, ls=(0, (2, 2)), label=name + ": training")
        axis.axvline(18500, color=BLUE, lw=1, ls=(0, (1, 2))); axis.set_xscale("log"); axis.set_xlim(2000, 80000); axis.set_xlabel("training steps")
        lo = min(np.nanmin([d[k][j] for _, d in c if _ > 2000]) for c in (old, new) for j in (0, 1)); hi = max(at(c, 2500, k, 1, 0.2) for c in (old, new))
        axis.set_ylim(lo * 0.9, hi * 1.1); axis.yaxis.grid(True, color=GRID); axis.set_axisbelow(True)
        axis.set_title(label[0].upper() + label[1:] + " term", loc="left", fontweight="bold", color=INK, fontsize=11); axis.set_ylabel("loss term (standardized units)")
        axis.set_xticks([2000, 5000, 10000, 20000, 40000, 80000]); axis.set_xticklabels(["2k", "5k", "10k", "20k", "40k", "80k"]); axis.minorticks_off()
    ax[1].legend(frameon=False, fontsize=8.5, loc="lower left"); ax[0].annotate("new model: warm restart", (18500, ax[0].get_ylim()[1]), xytext=(5, -10), textcoords="offset points", color=BLUE, fontsize=8.5)
    fig.savefig(OUT / "stage1_step_scaling.png", dpi=150, bbox_inches="tight", facecolor="white"); print(OUT / "stage1_step_scaling.png")


if __name__ == "__main__":
    main()
