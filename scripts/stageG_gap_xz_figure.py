"""What the horizontal part of the surrogate-against-Bmad distance looks like: each particle's unstreaked screen x (TCAV
off, in bunch um = screen x / streak calibration) against its longitudinal position z, for Bmad's beam and the
surrogate's, at rows from the smallest to the largest horizontal part (results/stageG/gap/xswap_<probe>.json of
stageG_gap_xswap.py). The streaked image's time axis shows z plus this x, so structure here is structure on the time axis.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_xz_figure.py PROBE [N_ROWS]
-> results/stageG/figures/gap_xz_<probe>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402
from stageG_gap_beams import coords  # noqa: E402


@torch.no_grad()
def main():
    name = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    sw = json.loads((REPO / "results/stageG/gap" / f"xswap_{name}.json").read_text())
    hor = np.array([o["as_is"] - o["common_x"] for o in sw])
    order = np.argsort(hor)
    pick = [order[int(round(q))] for q in np.linspace(0.05, 0.95, n) * (len(order) - 1)]
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    by = {(r["run"], r["step"]): r for r in probe["rows"] if r["point"] == "fit"}
    fig, ax = plt.subplots(2, n, figsize=(3.3 * n, 6.0), squeeze=False)
    for j, k in enumerate(pick):
        o = sw[k]
        r = by[(o["run"], o["step"])]
        i = pos[(r["run"], r["step"])]
        bs, qd, qw = m._beam(m.knobs()[[i]], [i])
        bb, qdb, qwb, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
        zs, xs, _, qs, ns, _ = coords(m, bs, qd, qw)
        zb, xb, _, qb, nb, _ = coords(m, bb, qdb, qwb)
        zs, zb = zs - np.average(zs, weights=qs), zb - np.average(zb, weights=qb)
        xs, xb = xs - np.average(xs, weights=qs), xb - np.average(xb, weights=qb)
        zl = np.quantile(zb, [0.002, 0.998]) + np.array([-15.0, 15.0])
        xl = np.quantile(np.concatenate([xb, xs]), [0.002, 0.998]) + np.array([-10.0, 10.0])
        for a, (z, x, q, lab) in zip(ax[:, j], ((zb, xb, qb, "Bmad"), (zs, xs, qs, "surrogate"))):
            a.hist2d(z, x, bins=(140, 110), range=(tuple(zl), tuple(xl)), weights=q / q.sum(), cmap="viridis", cmin=None)
            a.set_xlabel("z (um)", fontsize=8)
            a.tick_params(labelsize=7)
            if j == 0:
                a.set_ylabel(f"{lab}\nunstreaked screen x (bunch um)", fontsize=8)
        ax[0, j].set_title(f"{o['run']} step {o['step']} ({o['scan_deg']:+.2f} deg)\nas is {o['as_is']:.2f}, horizontal part {hor[k]:.2f}", fontsize=8)
    fig.suptitle(f"{name}: unstreaked screen x against z, rows from the smallest to the largest horizontal part of the distance", fontsize=10)
    fig.tight_layout()
    out = REPO / "results/stageG/figures" / f"gap_xz_{name}.png"
    fig.savefig(out, dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
