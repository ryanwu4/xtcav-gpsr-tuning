"""Pilot figure: the modelled drive-witness spacing at the XTCAV over L1 and L2 phase (E331-like injector, 8.8 ps
delay; E300-like at 9 ps), with the measured sessions' scans at their prior L2 (thin) and at the L2 that matches
the measured separations (bold).  python scripts/stageG_pilot_figure.py -> results/stageG/notebook/pilot_map.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageG_pilot_analysis as A

INK, MUTED, FAINT, GRID = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1"
CMAP = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#E9EBEE", "#eb6834"])


def main():
    rows = A.load_pilot()
    coef = {p: A.fit([r for r in rows if r["preset"] == p and r["sextupoles"] == "readback"])[0] for p in ("E331like", "E300like")}
    S = lambda p, l1, l2, dl: A.design(l1, l2, dl) @ coef[p]
    summ = json.loads((A.OUT / "summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    g1, g2 = np.meshgrid(np.linspace(-27, -16.5, 120), np.linspace(-52, -26, 160))
    norm = TwoSlopeNorm(vmin=-300, vcenter=0, vmax=900)
    for ax, (preset, dl, title) in zip(axes, (("E331like", 8.8, "E331-like injector (2.15 nC), laser delay 8.8 ps"),
                                               ("E300like", 9.0, "E300-like injector (1.6 nC), laser delay 9.0 ps"))):
        Z = S(preset, g1.ravel(), g2.ravel(), np.full(g1.size, dl)).reshape(g1.shape)
        im = ax.pcolormesh(g1, g2, np.clip(Z, -300, 900), cmap=CMAP, norm=norm, shading="auto", rasterized=True)
        cs = ax.contour(g1, g2, Z, levels=[0, 100, 200, 300], colors=INK, linewidths=[1.6, 0.8, 0.8, 0.8])
        ax.clabel(cs, fmt=lambda v: f"{v:.0f} µm", fontsize=8.5, colors=INK)
        pts = [r for r in rows if r["preset"] == preset and r["sextupoles"] == "readback" and abs(r["delay_ps"] - dl) < 0.05]
        ax.scatter([r["L1PhaseSet"] for r in pts], [r["L2PhaseSet"] for r in pts], s=9, color="white", edgecolor=MUTED, linewidth=0.6, zorder=3)
        ax.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=11)
        ax.set_xlabel("L1 phase (deg)")
    for run, p in summ["E331"]["runs"].items():
        axes[0].plot([p["L1_deg"]] * 2, [p["L2_prior_min"], p["L2_prior_max"]], color=MUTED, lw=1.2, alpha=0.9, zorder=4)
        axes[0].plot([p["L1_deg"] + 0.08] * 2, [p["L2_match_min"], p["L2_match_max"]], color=INK, lw=2.6, solid_capstyle="round", zorder=5)
    for run, p in summ["E300"]["runs"].items():
        m = p["by_delay"]["9.0"]
        axes[1].plot([p["L1_deg"]] * 2, p["L2_prior"], color=MUTED, lw=1.2, alpha=0.9, zorder=4)
        axes[1].plot([p["L1_deg"] + 0.08] * 2, m["L2_match"], color=INK, lw=2.6, solid_capstyle="round", zorder=5)
    axes[0].set_ylabel("L2 phase (deg, vector sum)")
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.015); cb.set_label("modelled spacing at the XTCAV (µm)"); cb.outline.set_visible(False)
    h = [plt.Line2D([], [], color=MUTED, lw=1.2, label="measured scans at the old L2 anchor"),
         plt.Line2D([], [], color=INK, lw=2.6, label="the same scans shifted to match the measured separations"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4, label="pilot rows at this delay")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.45, -0.06))
    out = A.XG / "results" / "stageG" / "notebook" / "pilot_map.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white"); print(out)
    for p, dl in (("E331like", 8.8), ("E300like", 9.0)):
        print(p, {f"L1 {l1} L2 {l2}": round(float(S(p, [l1], [l2], [dl])[0])) for l1, l2 in ((-21.5, -39.0), (-21.5, -36.0), (-21.5, -42.0), (-20.3, -35.5), (-23.5, -39.0))})


if __name__ == "__main__":
    main()
