"""Measured vs model DTOTR2 images of a D1203 fit (or its start state) at a few steps: both streak signs and TCAV off,
in the fit's orientation (rows flipped / signs swapped as HYP), with the step's TV per channel. First check of the
12-03 fit set-up (orientation, scale, energy axis) and of the fitted state.

  (fit env) python scripts/stageG_d1203_images.py results/stageE/fits/TAG.json [--rows 0 20 40 60 80 100] [--seed-index -1]
-> results/stageG/d1203/images_TAG.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--rows", type=int, nargs="+", default=[0, 20, 40, 60, 80, 100])
    ap.add_argument("--fit-index", type=int, default=-1)
    ap.add_argument("--prior", action="store_true", help="the start (prior) state instead of the fitted one")
    a = ap.parse_args()
    d = json.loads(Path(a.fit).read_text())
    F.configure_from_fit(d)
    cfg, cfg_d2, models, tgts, metas, runs_of = F.make_models(d["sessions"], d["variant"], "win", "cuda", seed=0)
    if not a.prior:
        F.load_state(models, d["fits"][a.fit_index]["state"])
    m, t, meta = models[0], tgts[0], metas[0]
    rows = [r for r in a.rows if r < m.base.shape[0]]
    with torch.no_grad():
        imgs, splits, off = m.forward_full(rows=rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 6, figsize=(15, 2.6 * len(rows)), constrained_layout=True)
    for i, r in enumerate(rows):
        pairs = [(t["images"][0, r], imgs[0, i], "slot +1"), (t["images"][1, r], imgs[1, i], "slot -1"),
                 (t["off"][r], off[i], "off")]
        for j, (mt, md, nm) in enumerate(pairs):
            tv = float((mt - md).abs().sum())
            for k, (im, who) in enumerate(((mt, "meas"), (md, "model"))):
                axx = ax[i, 2 * j + k]
                axx.imshow(im.cpu().numpy(), aspect="auto", cmap="viridis")
                axx.set_xticks([]), axx.set_yticks([])
                axx.set_title(f"{meta[r]['run']} step {meta[r]['step']} {nm} {who}" + (f" TV {tv:.2f}" if k else ""), fontsize=7)
    out = REPO / "results/stageG/d1203" / f"images_{d['tag']}{'_prior' if a.prior else ''}.png"
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
