"""Stage E check: how much model charge lands outside the 300x160 render grid?

The model renders un-anchored on the analysis grid centred on the screen axis (x = y = 0), then
COM-centres the IMAGE with zero padding (fit.ForwardModel._render / _anchor). The real targets are
COM-centred in the larger 450x300 hand-crop frame first and cropped after. So model charge beyond
+-150 px (x) / +-80 px (y) of the screen axis is lost, and when the model centroid sits off axis the
grid edge shows up inside the anchored frame as a hard cut. Per step and TCAV sign: particle
centroid [px from the screen axis] and the charge fraction inside the grid (x and y separately).
CPU only.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_clip_check.py results/stageE/fits/E331_w2.json [seed] [row stride]
-> results/stageE/diag/clip_<tag>_s<seed>.json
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

REC = []
_orig = F.render_two_bunch


def _rec(drive_xy, witness_xy, q_drive, q_witness, grid, **kw):
    x = torch.cat([drive_xy[0], witness_xy[0]], -1) / (PIXEL_UM * 1e-6)
    y = torch.cat([drive_xy[1], witness_xy[1]], -1) / (PIXEL_UM * 1e-6)
    if kw.get("y_scale") is not None:
        y = y * kw["y_scale"]
    q = torch.cat([torch.broadcast_to(q_drive, drive_xy[0].shape),
                   torch.broadcast_to(q_witness, witness_xy[0].shape)], -1)
    w = q / q.sum(-1, keepdim=True)
    hx, hy = (NX - 1) / 2 + 0.5, (NY - 1) / 2 + 0.5
    REC.append({"x_com": (w * x).sum(-1).tolist(), "y_com": (w * y).sum(-1).tolist(),
                "in_x": (w * (x.abs() <= hx)).sum(-1).tolist(), "in_y": (w * (y.abs() <= hy)).sum(-1).tolist(),
                "in_xy": (w * ((x.abs() <= hx) & (y.abs() <= hy))).sum(-1).tolist()})
    return _orig(drive_xy, witness_xy, q_drive, q_witness, grid, **kw)


F.render_two_bunch = _rec


@torch.no_grad()
def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    E.MODEL, E.RUN_GAIN = fit["model"], fit["run_gain"]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else min(fit["fits"], key=lambda q: q["final_img_loss"])["seed"]
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    f = next(q for q in fit["fits"] if q["seed"] == seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
    _, _, models, tgts, metas, runs_of = E.make_models(fit["sessions"], fit["variant"], "full", "cpu", seed=seed)
    E.load_state(models, f["state"])
    out = {}
    for m, t, meta, runs in zip(models, tgts, metas, runs_of):
        rows = list(range(0, m.base.shape[0], stride))
        for lo in range(0, len(rows), E.CHUNK):
            r = rows[lo:lo + E.CHUNK]
            REC.clear()
            m.forward_full(rows=r)
            for sgn, rec in zip(("+V", "-V", "off"), REC):          # forward_full renders +1, -1, 0
                for k, i in enumerate(r):
                    q = meta[i]
                    d = out.setdefault(f"{q['session']}/{q['run']}", {})
                    has = (sgn == "off") or float(t["images"][0 if sgn == "+V" else 1, i].sum()) > 0
                    d.setdefault(sgn, []).append({"step": q["step"], "scan": q["scan_deg"], "target": has,
                                                  **{kk: vv[k] for kk, vv in rec.items()}})
        for run in {f"{q['session']}/{q['run']}" for q in meta}:
            spec = next(x for x in runs if f"{meta[0]['session']}/{x['run']}" == run)
            for sgn, lst in out[run].items():
                tl = [e for e in lst if e["target"]] if sgn != "off" else lst
                if not tl:
                    continue
                win = [e for e in tl if e["step"] in spec["window"]]
                def s(v, key):
                    return f"{min(e[key] for e in v):.3f}" if v else "-"
                print(f"{run} {sgn:3s} (n {len(tl)}, window {len(win)}): x-com {min(e['x_com'] for e in tl):+6.1f}.."
                      f"{max(e['x_com'] for e in tl):+6.1f} px; min charge in grid x {s(tl, 'in_x')} y {s(tl, 'in_y')} "
                      f"xy {s(tl, 'in_xy')}; window min xy {s(win, 'in_xy')}", flush=True)
    p = E.OUT / "diag" / f"clip_{fit['tag']}_s{seed}.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
