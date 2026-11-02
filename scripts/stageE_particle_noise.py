"""Stage E phase 0: how many particles does the fit need once the fitted blur is on?

At the joint E300 window fit's state (J_win, best restart), renders every window step with two
independent particle draws (model seeds 0 and 1) for several particle counts, and reports
  - pair noise: TV between the two draws (the sampling noise the loss sees, x2 roughly),
  - loss level: mean TV of each draw against the real targets,
  - bias: TV of the N-particle render against the 65k reference draw (seed 0),
per image (both streak signs; TCAV-off images separately), plus the time per render chunk.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_particle_noise.py
-> results/stageE/particle_noise.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as R  # noqa: E402

COUNTS = (65536, 32768, 16384, 8192)


@torch.no_grad()
def render(m, B):
    imgs, offs = [], []
    for lo in range(0, B, 6):
        rows = list(range(lo, min(lo + 6, B)))
        i, _, o = m.forward_full(rows=rows)
        imgs.append(i); offs.append(o)
    return torch.cat(imgs, 1), torch.cat(offs, 0)


def main():
    dev = "cuda"
    fit = json.loads((R.OUT / "fits" / "J_win.json").read_text())
    st = min(fit["fits"], key=lambda x: x["final_img_loss"])["state"]
    cfg0, setup, base, ridx, scan, tgt, meta = R.build(R.ORDER, "win", False, dev)
    B = base.shape[0]
    ref = None
    out = {}
    for n in COUNTS:
        draws = []
        for seed in (0, 1):
            cfg = {**cfg0, "n_particles": n}
            m, _ = R.make_model(cfg, setup, base, ridx, scan, dev, seed=seed)
            R.load_state(m, st)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            draws.append(render(m, B))
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            del m; torch.cuda.empty_cache()
        if ref is None:
            ref = draws[0]
        tv = lambda a, b: (a - b).abs().sum(dim=(-2, -1))
        pair, pair_off = tv(draws[0][0], draws[1][0]), tv(draws[0][1], draws[1][1])
        loss = [tv(d[0], tgt["images"]).mean().item() for d in draws]
        bias = tv(draws[0][0], ref[0]) if n != COUNTS[0] else torch.zeros(1)
        out[n] = {"pair_tv_median": pair.median().item(), "pair_tv_max": pair.max().item(),
                  "pair_off_median": pair_off.median().item(), "loss_tv": loss,
                  "bias_vs_65k_median": bias.median().item(), "render_s": dt}
        print(f"N {n:6d}: pair noise TV median {out[n]['pair_tv_median']:.3f} (max {out[n]['pair_tv_max']:.3f}), "
              f"off {out[n]['pair_off_median']:.3f}; loss TV {loss[0]:.4f} / {loss[1]:.4f}; "
              f"vs 65k draw {out[n]['bias_vs_65k_median']:.3f}; render all rows {dt:.1f} s", flush=True)
    path = R.REPO / "results" / "stageE" / "particle_noise.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
