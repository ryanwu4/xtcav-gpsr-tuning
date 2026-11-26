"""Two conformal report cards side by side (Ryan 11-26): the incumbent with the beam latent against the model without
it, both on the calibration set energyfb_uniform_2026-11-16 (cards from scripts/stageG_latent_test_card.py).

  python scripts/stageG_latent_test_card_figure.py
-> results/stageG/latent_test/figures/card_bars.png     90 % bar of each beam property as a share of the no-model bar
   results/stageG/latent_test/figures/card_region.png   6D radius of every calibration setting, and the radius per fifth
                                                        of the compression phase
   results/stageG/latent_test/card/compare.txt          the numbers of both cards in one table
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

XG = Path(__file__).resolve().parents[1]
CARD = XG / "results/stageG/latent_test/card"
FIG = XG / "results/stageG/latent_test/figures"
OLD, NEW = "c_h_long_ema", "c_h_long_nolatent_ema"
LABELS = ("With latent (old incumbent)", "Without latent (new)")
BLUE, ORANGE, INK, INK2, MUTED, GRID, AXIS, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
PROPS = [("bunch_spacing", "Bunch spacing"), ("drive_norm_emit_x", "Drive emittance x"), ("drive_norm_emit_y", "Drive emittance y"),
         ("witness_norm_emit_x", "Witness emittance x"), ("witness_norm_emit_y", "Witness emittance y"),
         ("drive_peak_current", "Drive slice peak current"), ("witness_peak_current", "Witness slice peak current"),
         ("drive_gauss_peak", "Drive Gaussian peak current"), ("witness_gauss_peak", "Witness Gaussian peak current"),
         ("drive_dispersion_x", "Drive dispersion x"), ("drive_dispersion_y", "Drive dispersion y"),
         ("witness_dispersion_x", "Witness dispersion x"), ("witness_dispersion_y", "Witness dispersion y")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bars(R):
    fig, ax = plt.subplots(figsize=(11.5, 6.8), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(PROPS))[::-1]
    for yi, (key, name) in zip(y, PROPS):
        a, b = R[0]["scalars"][key], R[1]["scalars"][key]
        ax.plot([a["share_of_no_model"], b["share_of_no_model"]], [yi, yi], color=AXIS, lw=2, zorder=1)
        ax.scatter(a["share_of_no_model"], yi, s=70, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.scatter(b["share_of_no_model"], yi, s=70, color=ORANGE, edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.text(0.74, yi, f"{a['bar']}  →  {b['bar']}".replace("+/-", "±").replace("x/", "×/"), va="center", ha="left", fontsize=9.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in PROPS], color=INK, fontsize=10)
    ax.set_xlim(0, 0.95)
    ax.set_xticks(np.arange(0, 0.71, 0.1))
    ax.set_ylim(-0.7, len(PROPS) - 0.3)
    ax.set_xlabel("90 % bar as a share of the no-model bar (lower = the model knows more)", color=INK2, fontsize=10, x=0.37)
    ax.text(0.74, len(PROPS) - 0.35, "bar: old  →  new", va="bottom", ha="left", fontsize=9.5, color=MUTED)
    ax.scatter([], [], s=70, color=BLUE, label=LABELS[0])
    ax.scatter([], [], s=70, color=ORANGE, label=LABELS[1])
    ax.legend(loc="lower right", bbox_to_anchor=(0.72, 0.02), frameon=False, fontsize=10, labelcolor=INK2)
    fig.suptitle("Conformal error bars on beam properties, 985 calibration settings", x=0.03, y=0.97, ha="left", fontsize=14, color=INK)
    fig.subplots_adjust(left=0.22, right=0.98, bottom=0.1, top=0.9)
    fig.savefig(FIG / "card_bars.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(FIG / "card_bars.png")


def region(R, S):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), facecolor=SURFACE)
    edges = np.linspace(3, 14, 56)
    for b, bunch in enumerate(("drive", "witness")):
        ax = axes[0, b]
        style(ax)
        perfect = R[0]["region"][f"6d_{bunch}"]["perfect_radius"]
        for s, r, c, lab in zip(S, R, (BLUE, ORANGE), LABELS):
            v = s["s6"][:, b]
            v = v[np.isfinite(v)]
            ax.hist(np.clip(v, None, edges[-1] - 1e-6), bins=edges, color=c, alpha=0.55, edgecolor="none", label=lab)
            th = r["region"][f"6d_{bunch}"]["threshold"]
            ax.axvline(th, color=c, lw=2)
            ax.text(th + 0.12, ax.get_ylim()[1] * (0.93 if c == ORANGE else 0.8), f"90 % of settings\nbelow {th:.2f}", color=INK, fontsize=9.5, va="top")
        ax.axvline(perfect, color=MUTED, lw=1.5, label=f"Perfect flow ({perfect:.2f})")
        ax.set_title(f"{bunch.capitalize()} bunch", loc="left", fontsize=12, color=INK)
        ax.set_xlabel("6D radius holding 95 % of a simulated beam's particles (14 and above in the last bin)", color=INK2, fontsize=9.5)
        if b == 0:
            ax.set_ylabel("calibration settings", color=INK2, fontsize=10)
        ax = axes[1, b]
        style(ax)
        for r, c, lab in zip(R, (BLUE, ORANGE), LABELS):
            th = r["region"][f"6d_{bunch}"]["threshold_by_fifth"]
            ax.plot(range(1, 6), th, color=c, lw=2, marker="o", ms=8, mec=SURFACE, mew=1.5, label=lab)
            for i, t in enumerate(th):
                ax.text(i + 1, t + (0.28 if c == BLUE else -0.28), f"{t:.1f}", ha="center", va="bottom" if c == BLUE else "top", fontsize=9, color=INK2)
        ax.axhline(perfect, color=MUTED, lw=1.5)
        ax.text(5.35, perfect + 0.1, "perfect flow", ha="right", va="bottom", fontsize=9, color=MUTED)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.6, 5.4)
        ax.set_ylim(3, 11.5)
        ax.set_xlabel(f"fifth of the {'L2' if b == 0 else 'L1'} phase range, low to high", color=INK2, fontsize=10)
        if b == 0:
            ax.set_ylabel("radius covering 90 % of the settings in that fifth", color=INK2, fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.98, 0.945), ncol=3, frameon=False, fontsize=10, labelcolor=INK2)
    fig.suptitle("6D region on the calibration set: radius of every setting (top) and along the compression phase (bottom)", x=0.03, y=0.975, ha="left", fontsize=13.5, color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.875, wspace=0.14, hspace=0.3)
    fig.savefig(FIG / "card_region.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(FIG / "card_region.png")


def table(R):
    L = [f"{'target':30s} {'old incumbent (latent)':>26s} {'new (no latent)':>26s}", ""]
    row = lambda n, a, b: L.append(f"{n:30s} {a:>26s} {b:>26s}")
    for key, name in PROPS:
        a, b = R[0]["scalars"][key], R[1]["scalars"][key]
        f = lambda s: f"{s['bar']} ({s['share_of_no_model']:.2f}; {s['bias_text']})"
        row(name, f(a), f(b))
    L.append("")
    for bunch in ("drive", "witness"):
        a, b = R[0]["region"][f"6d_{bunch}"], R[1]["region"][f"6d_{bunch}"]
        row(f"6D radius, {bunch}", f"{a['threshold']:.2f}", f"{b['threshold']:.2f}")
        row("  per fifth", ", ".join(f"{t:.1f}" for t in a["threshold_by_fifth"]), ", ".join(f"{t:.1f}" for t in b["threshold_by_fifth"]))
        row("  coverage per fifth %", ", ".join(f"{100 * t:.0f}" for t in a["coverage_by_fifth"]), ", ".join(f"{100 * t:.0f}" for t in b["coverage_by_fifth"]))
        row("  volume / ellipsoid", f"{a['volume']['one_over_ellipsoid']:.2f}", f"{b['volume']['one_over_ellipsoid']:.2f}")
        row("  adaptive volume / ellipsoid", f"{a['volume']['adaptive_over_ellipsoid']:.2f}", f"{b['volume']['adaptive_over_ellipsoid']:.2f}")
    L.append("")
    for bunch in ("drive", "witness"):
        for k, n in (("img16", "LPS image 16x16"), ("img32", "LPS image 32x32"), ("img64", "LPS image 64x64"), ("profile", "current profile")):
            a, b = R[0]["screens"][f"{bunch}_{k}"], R[1]["screens"][f"{bunch}_{k}"]
            f = lambda s: f"{s['threshold']:.2f} (median {s['median_score']:.2f})"
            row(f"{n}, {bunch}", f(a), f(b))
        a, b = R[0]["screens"][f"{bunch}_slice_ratio"], R[1]["screens"][f"{bunch}_slice_ratio"]
        row(f"slice spread ratio, {bunch}", f"{a['median']:.2f}", f"{b['median']:.2f}")
    (CARD / "compare.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    R = [json.loads((CARD / m / "report.json").read_text()) for m in (OLD, NEW)]
    S = [dict(np.load(CARD / m / "scores.npz")) for m in (OLD, NEW)]
    for r in R:
        assert r["table"]["path"] == R[0]["table"]["path"], "the two cards are on different tables"
    FIG.mkdir(parents=True, exist_ok=True)
    table(R)
    bars(R)
    region(R, S)


if __name__ == "__main__":
    main()
