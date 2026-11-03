"""Stage E check of ForwardModel(beam_frame=True) at a FIXED fitted state (no refit).

Renders every step (row stride optional) with the screen-axis window (old) and the beam-centred
frame (new): per run, the charge fraction kept (old: particles inside the axis-centred grid; new:
the COM-centred frame image inside the analysis crop), the image TV between old and new,
and each one's TV to the target (target slots only). Expected: E300 (fully inside the grid) nearly
unchanged; E331 back to ~all charge inside. CPU only.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_beamframe_check.py results/stageE/fits/E300_w2.json [seed] [row stride]
-> results/stageE/diag/beamframe_<tag>_s<seed>.json
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402
from xtcav_gpsr_tuning import fit as F  # noqa: E402
from xtcav_gpsr_tuning.screen import NX, NY, PIXEL_UM  # noqa: E402

IN_GRID = []
_orig = F.render_two_bunch


def _rec(drive_xy, witness_xy, q_drive, q_witness, grid, **kw):
    x = torch.cat([drive_xy[0], witness_xy[0]], -1) / (PIXEL_UM * 1e-6)
    y = torch.cat([drive_xy[1], witness_xy[1]], -1) / (PIXEL_UM * 1e-6) * kw["y_scale"]
    q = torch.cat([torch.broadcast_to(q_drive, drive_xy[0].shape),
                   torch.broadcast_to(q_witness, witness_xy[0].shape)], -1)
    inside = (x.abs() <= (NX - 1) / 2 + 0.5) & (y.abs() <= (NY - 1) / 2 + 0.5)
    IN_GRID.append(((q * inside).sum(-1) / q.sum(-1)).tolist())
    return _orig(drive_xy, witness_xy, q_drive, q_witness, grid, **kw)


F.render_two_bunch = _rec
CROP = []
_orig_anchor = F.ForwardModel._anchor


def _anchor_rec(self, img):
    """beam_frame: record the fraction of each COM-centred frame image inside the analysis crop."""
    if self.beam_frame:
        c = F.com_center_image(img)
        g, (H, W) = self.s.grid, c.shape[-2:]
        r0, c0 = (H - g.ny) // 2, (W - g.nx) // 2
        CROP.append((c[..., r0:r0 + g.ny, c0:c0 + g.nx].sum((-2, -1)) / c.sum((-2, -1))).tolist())
    return _orig_anchor(self, img)


F.ForwardModel._anchor = _anchor_rec


@torch.no_grad()
def render_all(fit, f, stride):
    _, _, models, tgts, metas, runs_of = E.make_models(fit["sessions"], fit["variant"], "full", "cpu", seed=f["seed"])
    E.load_state(models, f["state"])
    res = []
    for m, t, meta in zip(models, tgts, metas):
        rows = list(range(0, m.base.shape[0], stride))
        imgs, offs, grid = [], [], []
        for lo in range(0, len(rows), E.CHUNK):
            r = rows[lo:lo + E.CHUNK]
            IN_GRID.clear(), CROP.clear()
            im, _, off = m.forward_full(rows=r)
            imgs.append(im), offs.append(off)
            grid.append(np.asarray(CROP[-3:] if E.BEAM_FRAME else IN_GRID[-3:]))   # +V, -V, off of this chunk
        res.append({"rows": rows, "imgs": torch.cat(imgs, 1), "off": torch.cat(offs, 0),
                    "grid": np.concatenate(grid, 1), "t": t, "meta": meta, "runs": runs_of[len(res)]})
    return res


def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    E.MODEL, E.RUN_GAIN = fit["model"], fit["run_gain"]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else min(fit["fits"], key=lambda q: q["final_img_loss"])["seed"]
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    f = next(q for q in fit["fits"] if q["seed"] == seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    out = {}
    E.BEAM_FRAME = False
    old = render_all(fit, f, stride)
    E.BEAM_FRAME = True
    new = render_all(fit, f, stride)
    for a, b in zip(old, new):
        t, meta = a["t"], a["meta"]
        for k, i in enumerate(a["rows"]):
            q = meta[i]
            d = out.setdefault(f"{q['session']}/{q['run']}", {"n": 0, "old_vs_new": [], "tv_old": [], "tv_new": [],
                                                              "grid_old": [], "grid_new": [], "off_old_vs_new": [],
                                                              "off_tv_old": [], "off_tv_new": []})
            for s in (0, 1):
                tg = t["images"][s, i]
                if float(tg.sum()) <= 0:
                    continue
                io, inw = a["imgs"][s, k], b["imgs"][s, k]
                d["old_vs_new"].append(float((io - inw).abs().sum()))
                d["tv_old"].append(float((io - tg).abs().sum())), d["tv_new"].append(float((inw - tg).abs().sum()))
                d["grid_old"].append(float(a["grid"][s, k])), d["grid_new"].append(float(b["grid"][s, k]))
                d["n"] += 1
            d["off_old_vs_new"].append(float((a["off"][k] - b["off"][k]).abs().sum()))
            d["off_tv_old"].append(float((a["off"][k] - t["off"][i]).abs().sum()))
            d["off_tv_new"].append(float((b["off"][k] - t["off"][i]).abs().sum()))
    for run, d in out.items():
        if d["n"]:
            print(f"{run}: n {d['n']}; charge in grid old {min(d['grid_old']):.3f}..{max(d['grid_old']):.3f} new "
                  f"{min(d['grid_new']):.3f}..{max(d['grid_new']):.3f}; TV old-vs-new median {np.median(d['old_vs_new']):.3f} "
                  f"max {max(d['old_vs_new']):.3f}; TV to target old {np.mean(d['tv_old']):.3f} new {np.mean(d['tv_new']):.3f}; "
                  f"off old-vs-new median {np.median(d['off_old_vs_new']):.3f}", flush=True)
    p = E.OUT / "diag" / f"beamframe_{fit['tag']}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
