"""Notebook figure for the 2026-11-10 write-up: the E331 prior state tracked without and with the beam-energy feedback.
Left: the beam's mean energy relative to the energy the magnets are set for, at the four bend systems.
Right: the drive-witness spacing entering and leaving BC20 (medians over the 237 scan steps).

  python scripts/stageG_energy_frame_notebook_figure.py [feedback probe, default s2e_efb2_E331_prior]
-> results/stageG/notebook/energy_frame.png
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "notebook"
INK, MUTED, FAINT, GRID = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1"
ORANGE = "#eb6834"                    # tracking without the feedback; with the feedback = INK (Bmad's colour so far)
FB = sys.argv[1] if len(sys.argv) > 1 else "s2e_efb2_E331_prior"
# Bmad's reference momentum without the feedback at the E331 prior state (Tao, 2024-10-14 baseline offsets), MeV
P0C_OLD = {"ENDDL10": 119.289, "BL11356": 329.289, "BL14888": 4487.4, "BEGBC20": 9999.1}
POINTS = [("DL10", "ENDDL10", "BX0FBEG"), ("BC11", "BL11356", "BC11CBEG"), ("BC14", "BL14888", "ENDL2F"), ("BC20", "BEGBC20", "ENDL3F_2")]


def load(probe):
    return {d["idx"]: d for d in (json.loads(Path(f).read_text()) for f in glob.glob(str(REPO / "data" / probe / "sample_*.json")))}


def med(rows, ele, fn):
    v = [fn(r["specs"][ele]) for r in rows if ele in r["specs"] and r["specs"][ele].get("mean_energy_eV")]
    return float(np.median(v))


def main():
    new = load(FB)
    old = {i: r for i, r in load("s2e_probe_E331_gs").items() if i in new}
    spacing = lambda s: 1e6 * (s["PWitness_zCentroid"] - s["PDrive_zCentroid"])
    off_old = [100 * (med(old.values(), e, lambda s: s["mean_energy_eV"]) / (1e6 * P0C_OLD[e]) - 1) for _, e, _ in POINTS]
    off_new = [100 * float(np.median([r["specs"][p]["mean_energy_eV"] / r["energy_feedback"]["targets_eV"][p] - 1 for r in new.values()]))
               for _, _, p in POINTS]
    sp = {k: [med(D.values(), e, spacing) for e in ("BL14888", "XTCAVF")] for k, D in (("old", old), ("new", new))}
    print("rows", len(new), "energy offsets % old", np.round(off_old, 2), "new", np.round(off_new, 3), "spacing um", sp)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    y = np.arange(len(POINTS))[::-1]
    a.axvline(0, color=MUTED, lw=1, ls=(0, (1, 2)))
    a.text(0.05, len(POINTS) - 0.42, "energy the magnets are set for", color=MUTED, fontsize=9, va="center")
    for yi, o, n in zip(y, off_old, off_new):
        a.plot([o, n], [yi, yi], color=FAINT, lw=3, solid_capstyle="round", zorder=1)
        a.scatter([o], [yi], s=90, color=ORANGE, edgecolor="white", linewidth=2, zorder=3)
        a.scatter([n], [yi], s=90, color=INK, edgecolor="white", linewidth=2, zorder=3)
        a.text(o + (0.16 if o > 0 else -0.16), yi, f"{o:+.1f} %", ha="left" if o > 0 else "right", va="center", color=MUTED, fontsize=9.5)
    a.set_yticks(y, [p for p, _, _ in POINTS]); a.tick_params(axis="y", length=0, labelsize=11); a.set_ylim(-0.6, len(POINTS) - 0.2)
    a.set_xlim(-2.6, 4.2); a.xaxis.grid(True, color=GRID); a.set_axisbelow(True); a.spines["left"].set_visible(False)
    a.set_xlabel("beam mean energy relative to the magnets' energy (%)")
    a.set_title("Beam energy at the four bend systems", loc="left", fontweight="bold", color=INK, fontsize=12)

    x = [0, 1]
    for k, c in (("old", ORANGE), ("new", INK)):
        b.plot(x, sp[k], color=c, lw=2, zorder=2)
        b.scatter(x, sp[k], s=80, color=c, edgecolor="white", linewidth=2, zorder=3)
        b.text(-0.07, sp[k][0], f"{sp[k][0]:.0f}", ha="right", va="center", color=MUTED, fontsize=9.5)
        b.text(1.07, sp[k][1], f"{sp[k][1]:.0f}", ha="left", va="center", color=MUTED, fontsize=9.5)
    b.axhline(0, color=MUTED, lw=1, ls=(0, (1, 2))); b.text(0.5, 6, "bunches overlap", color=MUTED, fontsize=9, ha="center", va="bottom")
    b.set_xticks(x, ["entering BC20", "at the XTCAV"]); b.set_xlim(-0.35, 1.35); b.tick_params(axis="x", length=0, labelsize=10.5, colors=INK)
    b.set_ylim(-40, 260); b.yaxis.grid(True, color=GRID); b.set_axisbelow(True)
    b.set_ylabel("drive-witness spacing (µm)")
    b.set_title("What BC20 does to the spacing", loc="left", fontweight="bold", color=INK, fontsize=12)
    h = [plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=9, label="tracking without energy feedback (all data so far)"),
         plt.Line2D([], [], marker="o", ls="", color=INK, ms=9, label="tracking with energy feedback")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.09))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "energy_frame.png", dpi=160, bbox_inches="tight", facecolor="white")
    print(OUT / "energy_frame.png")


if __name__ == "__main__":
    main()
