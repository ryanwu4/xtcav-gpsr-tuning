"""Stage F: measured / surrogate / Bmad images of one S2E probe point (stageF_make_bmad_probe.py), the middle
fitted-window step of each streaked run, at the state's fitted streak and at the nominal streak (veff_frac 0).
Same render path as stageF_score_bmad_probe.py; model frame (high-y = drive), colour scale per row from the measured.

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src python scripts/stageF_bmad_probe_figure.py s2e_probe_E331_fc fc
-> data/<probe>/images_<point>.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageF_score_bmad_probe import REPO, bmad_beam, build, render  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("point")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"][a.point]
    m, t, pos, _ = build(pt["fit"], pt["state"], a.device)
    rows = [q for q in probe["rows"] if q["point"] == a.point]
    picks = []
    for run in dict.fromkeys(q["run"] for q in rows):
        rr = sorted((q for q in rows if q["run"] == run), key=lambda q: q["step"])
        picks.append(rr[len(rr) // 2])
    v0 = m.veff_frac.detach().clone()
    fig, ax = plt.subplots(len(picks), 6, figsize=(13, 1.6 * len(picks)), squeeze=False)
    for i, q in enumerate(picks):
        j = pos[(q["run"], q["step"])]
        s = 0 if float(t["images"][0, j].sum()) > 0 else 1
        real = t["images"][s, j].cpu().numpy()
        beam, qd, qw, _ = bmad_beam(m, pdir / f"sample_{q['idx']:05d}_XTCAVF.h5")
        vmax = float(np.percentile(real, 99.7))
        for k, nom in enumerate((False, True)):
            m.veff_frac.copy_(v0)
            if nom:
                m.veff_frac.zero_()
            ci = m.forward_full(rows=[j], sep_cal_scaled=F.E331_CAL_SCALED)[0][s, 0].cpu().numpy()
            bi = render(m, beam, qd, qw, j)[0][s, 0].cpu().numpy()
            ims = ([(real, f"{q['run']} step {q['step']} ({q['scan_deg']:+.2f} deg) measured")] if k == 0 else
                   [(real, "measured")])
            ims += [(ci, f"surrogate TV {np.abs(ci - real).sum():.2f}"), (bi, f"Bmad TV {np.abs(bi - real).sum():.2f}")]
            for c, (im, lab) in enumerate(ims):
                x = ax[i, 3 * k + c]
                x.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
                x.set_xticks([]), x.set_yticks([])
                x.set_title(lab, fontsize=7)
    m.veff_frac.copy_(v0)
    fig.suptitle(f"{a.probe} {a.point} ({pt['state']} state of {Path(pt['fit']).stem}): left 3 at the fitted streak "
                 f"({100 * float(m.veff_fraction()):+.0f} %), right 3 at the nominal streak; model frame, drive at high y",
                 fontsize=9)
    fig.tight_layout()
    out = pdir / f"images_{a.point}.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
