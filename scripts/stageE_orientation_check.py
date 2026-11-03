"""Stage E check: is the E331 TCAV sign pairing the same as E300's?

The fits use D3's orientation (flip rows, swap signs: camera +90 -> model slot 1) for both sessions.
The E331 targets look sign-swapped against E300 (camera -90 E331 images have the hook and tail of
camera +90 E300 images). Test: with a fitted state, score each target against the model image of
the slot it was paired with AND against the other slot (and, as a control, the same for E300).
CPU only (GPU 0 is busy with the queue).

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_orientation_check.py results/stageE/fits/E300+E331_A_w2.json [step stride]
-> results/stageE/orientation_check_<tag>.json
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402


@torch.no_grad()
def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    E.MODEL = fit["model"]
    E.RUN_GAIN = fit["run_gain"]
    best = min(fit["fits"], key=lambda f: f["final_img_loss"])
    _, _, models, tgts, metas, _ = E.make_models(fit["sessions"], fit["variant"], "win", "cpu", seed=best["seed"])
    E.load_state(models, best["state"])
    out = {"fit": sys.argv[1], "seed": best["seed"], "stride": stride, "runs": {}}
    for m, t, meta in zip(models, tgts, metas):
        rows = list(range(0, m.base.shape[0], stride))
        same, other = [], []
        for lo in range(0, len(rows), E.CHUNK):
            r = rows[lo:lo + E.CHUNK]
            imgs, _, _ = m.forward_full(rows=r)                         # (2, B, ny, nx)
            tg = t["images"][:, r]
            for k in range(len(r)):
                for s in (0, 1):
                    if float(tg[s, k].sum()) > 0:
                        same.append((meta[r[k]]["run"], float((imgs[s, k] - tg[s, k]).abs().sum())))
                        other.append(float((imgs[1 - s, k] - tg[s, k]).abs().sum()))
        for (run, a), b in zip(same, other):
            d = out["runs"].setdefault(f"{meta[0]['session']}/{run}", {"paired": [], "other_slot": []})
            d["paired"].append(a), d["other_slot"].append(b)
    for k, d in out["runs"].items():
        d["paired_mean"], d["other_mean"] = float(np.mean(d["paired"])), float(np.mean(d["other_slot"]))
        print(f"{k}: paired slot TV {d['paired_mean']:.3f}, other slot TV {d['other_mean']:.3f} "
              f"(n {len(d['paired'])} images)", flush=True)
    p = E.OUT / f"orientation_check_{fit['tag']}.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
