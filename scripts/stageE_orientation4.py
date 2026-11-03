"""Stage E sign-convention check: the four target orientations (flip rows x swap signs) for E331, scored with
a state that never saw E331 (E300_w2 best: shared knobs, blur, transfer correction; E331 at its base
settings, gain 1, no shifts). Relative to the orientation run_stageE_fit now uses (HYP["E331"]). TCAV-off
images test the row flip on their own.

  CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/stageE_orientation4.py [stride]   (CPU)
-> results/stageE/orientation4_E331.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402


@torch.no_grad()
def main():
    torch.set_num_threads(16)
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    fit = json.loads((E.OUT / "fits" / "E300_w2.json").read_text())
    E.MODEL, E.RUN_GAIN = fit["model"], fit["run_gain"]
    best = min(fit["fits"], key=lambda f: f["final_img_loss"])
    _, _, models, tgts, metas, _ = E.make_models(["E300", "E331"], "A", "win", "cpu", seed=0)
    E.load_state(models[:1], best["state"])
    m0, m = models
    m0.delta_sess_raw.copy_(m0.delta_raw)
    m.delta_sess_raw.zero_()
    t, meta = tgts[1], metas[1]
    rows = list(range(0, m.base.shape[0], stride))
    keys = ("as_used", "swap", "flip", "flip+swap")
    res = {k: [] for k in keys}
    off = {"as_used": [], "flip": []}
    for lo in range(0, len(rows), E.CHUNK):
        r = rows[lo:lo + E.CHUNK]
        imgs, _, offm = m.forward_full(rows=r)
        tg = t["images"][:, r]
        for k in range(len(r)):
            for s in (0, 1):
                if float(tg[s, k].sum()) > 0:
                    a, b = tg[s, k], tg[s, k].flip(-2)
                    res["as_used"].append(float((imgs[s, k] - a).abs().sum()))
                    res["swap"].append(float((imgs[1 - s, k] - a).abs().sum()))
                    res["flip"].append(float((imgs[s, k] - b).abs().sum()))
                    res["flip+swap"].append(float((imgs[1 - s, k] - b).abs().sum()))
            o = t["off"][r[k]]
            if float(o.sum()) > 0:
                off["as_used"].append(float((offm[k] - o).abs().sum()))
                off["flip"].append(float((offm[k] - o.flip(-2)).abs().sum()))
    out = {"stride": stride, "n_streaked": len(res["as_used"]), "n_off": len(off["as_used"]),
           "streaked_mean_tv": {k: float(np.mean(v)) for k, v in res.items()},
           "streaked_best_frac": {k: float(np.mean(np.argmin(np.array([res[q] for q in keys]), 0) == i))
                                  for i, k in enumerate(keys)},
           "off_mean_tv": {k: float(np.mean(v)) for k, v in off.items()},
           "off_flip_better_frac": float(np.mean(np.array(off["flip"]) < np.array(off["as_used"])))}
    print(json.dumps(out, indent=1))
    (E.OUT / "orientation4_E331.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
