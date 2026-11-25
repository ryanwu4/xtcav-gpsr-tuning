"""Time and energy projections of the measured, surrogate and Bmad images at a few rows of a probe, from the smallest to
the largest surrogate-against-Bmad distance (images of stageG_gap_images.py).

  python scripts/stageG_gap_profiles.py PROBE N_ROWS OUT.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "gap"


def main():
    name, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    z = np.load(OUT / f"images_{name}.npz")
    rows = json.loads((OUT / f"images_{name}.json").read_text())["rows"]
    gap = np.array([r["tv_cnf_bmad"] for r in rows])
    order = np.argsort(gap)
    pick = [order[int(round(q))] for q in np.linspace(0.05, 0.95, n) * (len(order) - 1)]
    fig, ax = plt.subplots(3, n, figsize=(3.1 * n, 7.2), gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for j, i in enumerate(pick):
        r, s, b = (z[k][i] / z[k][i].sum() for k in ("real", "cnf", "bmad"))
        ax[0, j].imshow(np.concatenate([r, s, b], 0), aspect="auto", cmap="viridis", vmax=max(r.max(), b.max()))
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([80, 240, 400]); ax[0, j].set_yticklabels(["meas", "surr", "Bmad"] if j == 0 else [])
        ax[0, j].set_title(f"{rows[i]['run']} step {rows[i]['step']} ({rows[i]['scan_deg']:+.2f} deg)\nsurr-Bmad {gap[i]:.2f}", fontsize=8)
        for a, axis, lab in ((ax[1, j], 0, "time (px)"), (ax[2, j], 1, "energy (px)")):
            a.plot(r.sum(axis), color="#9aa0a6", lw=1.0, label="measured")
            a.plot(b.sum(axis), color="#111111", lw=1.2, label="Bmad")
            a.plot(s.sum(axis), color="#2a78d6", lw=1.2, label="surrogate")
            a.set_xlabel(lab, fontsize=8); a.tick_params(labelsize=7); a.set_yticks([])
            a.set_title(f"TV surr-Bmad {np.abs(s.sum(axis) - b.sum(axis)).sum():.2f}", fontsize=8)
    ax[1, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{name}: rows from the smallest to the largest surrogate-Bmad distance", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("->", path)


if __name__ == "__main__":
    main()
