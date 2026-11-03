"""Slide version of progression.png (stageD3_figures.figure_progression): black background, 16:9, images only.

Rows follow one cumulative path through the ablation (results/stageD3/ablation.json): measured, then
the unfitted model with the joint fit's parameter groups switched on one at a time, nothing refitted:
none -> knobs -> phase+knobs -> blur+phase+knobs. This is the greedy path (each row adds the group that
lowers the mean error most) and every run's error falls at every row. Each panel's TV is the image error
at that step (Ryan 11-03: no error scatter, TV in the panel's upper right).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageD3_progression_slide.py
-> results/stageD3/figures/progression_slide_dark.{png,pdf}
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageD3_figures import DS, FIG, ORDER, OUT, RUN_COLORS, real_plus  # noqa: E402

PATH = (("none", "No fit", None),
        ("knobs", "+ machine knobs", "31 parameters"),
        ("phase+knobs", "+ L1, L2 phases", "& scan gain, 7 parameters"),
        ("blur+phase+knobs", "Final fit", "+ image blur, 2 parameters"))
COMPRESSION = ("most", "middle", "least")

# dark-surface steps of the same three hues as RUN_COLORS (dataviz reference palette, validated
# all-pairs on #000000 and #1a1a19; the light orange falls just outside the dark lightness band)
DARK_STEP = {"#eb6834": "#d95926", "#1baf7a": "#199e70", "#2a78d6": "#3987e5"}
SURF, INK, INK2 = "#000000", "#f0efec", "#c3c2b7"


def run_color(r):
    return DARK_STEP[RUN_COLORS[DS[r]]]


def main():
    sel = json.loads((OUT / "step_selection.json").read_text())
    ab = json.loads((OUT / "ablation.json").read_text())
    rn = np.load(OUT / "render" / "ablation.npz")
    meta, keep = ab["meta"], list(rn["keep"])
    tv = {k: np.asarray(v["per_image_tv"]) for k, v in ab["combos"].items()}
    win = {r: [i for i, q in enumerate(meta) if q["run"] == r and q["step"] in sel[DS[r]]["kept_steps"]]
           for r in ORDER}
    # same step as progression.png: final-fit -90 deg streak error closest to the run's window median
    final = tv["blur+phase+knobs"][0]
    show = {r: min(win[r], key=lambda i: abs(final[i] - np.median(final[win[r]]))) for r in ORDER}

    plt.rcParams.update({"font.size": 14, "pdf.fonttype": 42})
    W, H = 13.333, 7.5
    top, title_h, head, bottom = 0.22, 0.50, 0.78, 0.25
    gap_x, gap_y, obj_gap = 0.08, 0.08, 0.22
    img_h = (H - top - title_h - head - bottom - obj_gap - 3 * gap_y) / 5
    img_w = img_h * 300 / 160
    label_w = 3.0                                        # row labels, right-aligned left of the images
    x_img = (W - label_w - 3 * img_w - 2 * gap_x) / 2 + label_w   # label + image block centred
    y_obj = H - top - title_h - head - img_h            # bottom edge of the measured row
    y_rows = [y_obj - obj_gap - img_h - k * (img_h + gap_y) for k in range(len(PATH))]
    fig = plt.figure(figsize=(W, H), facecolor=SURF)
    fx, fy = (lambda x: x / W), (lambda y: y / H)

    fig.text(0.5, fy(H - top - 0.20), "What each part of the joint fit contributes", fontsize=24,
             fontweight="bold", color=INK, va="center", ha="center")

    # row labels
    x_lab = x_img - 0.22
    labels = [(y_obj, "Measured", "shot-averaged", True)]
    labels += [(y, main, sub, name == PATH[-1][0]) for y, (name, main, sub) in zip(y_rows, PATH)]
    for yb, main, sub, bold in labels:
        yc = yb + img_h / 2
        fig.text(fx(x_lab), fy(yc + (0.13 if sub else 0.0)), main, ha="right", va="center", fontsize=18,
                 color=INK, fontweight="bold" if bold else "normal")
        if sub:
            fig.text(fx(x_lab), fy(yc - 0.17), sub, ha="right", va="center", fontsize=14, color=INK2)

    fig.text(fx(x_lab), fy(y_obj + img_h + 0.10), "BC11 compression", ha="right", va="bottom", fontsize=14,
             color=INK2)

    # image grid
    halo = [pe.withStroke(linewidth=3.0, foreground="#000000", alpha=0.55)]
    renderer = fig.canvas.get_renderer()
    for j, r in enumerate(ORDER):
        i = show[r]
        real = real_plus(r)[meta[i]["step"]]
        vmax = float(np.percentile(real, 99.7))
        x = x_img + j * (img_w + gap_x)
        xc = x + img_w / 2
        t = fig.text(fx(xc + 0.13), fy(y_obj + img_h + 0.44), r, ha="center", va="bottom", fontsize=19,
                     fontweight="bold", color=INK)
        x0 = t.get_window_extent(renderer).x0 / fig.dpi
        fig.text(fx(x0 - 0.06), fy(y_obj + img_h + 0.445), "●", ha="right", va="bottom", fontsize=19,
                 color=run_color(r))
        fig.text(fx(xc), fy(y_obj + img_h + 0.10), COMPRESSION[j], ha="center", va="bottom", fontsize=14,
                 color=INK2)
        kk = keep.index(i)
        panels = [(y_obj, real, None)]
        panels += [(y, rn[name][0, kk].astype(np.float32), tv[name][0, i]) for y, (name, _, _) in zip(y_rows, PATH)]
        for yb, im, err in panels:
            ax = fig.add_axes([fx(x), fy(yb), fx(img_w), fy(img_h)])
            ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                      interpolation="antialiased")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor(plt.get_cmap("viridis")(0.0))   # no white sliver past the raster in the pdf
            for sp in ax.spines.values():
                sp.set_visible(False)
            if err is not None:
                ax.text(0.97, 0.94, f"TV {err:.2f}", color="white", fontsize=14, fontweight="bold",
                        ha="right", va="top", transform=ax.transAxes, path_effects=halo)

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"progression_slide_dark.{ext}", dpi=200, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
