"""Held-out score of a D1203 fit (Ryan 12-04: whole 30-min blocks held out, at zero block offset): the fitted state
(inputs, session offsets, gain, streak scales, blur, FF settings) on the held-out blocks with their block L1 / L2
offsets at 0, against the fitted blocks scored the same way (block offsets zeroed) and as fitted. Image TV per step
(mean over the two streak signs; TCAV-off TV beside it). Also the held-out blocks with their offsets interpolated in time
from the fitted blocks' (linear in block number, the end values held beyond the last fitted block): the drift between
blocks is real (the fitted L2 block offsets fall ~4 deg over the day), so this is the fairer forecast.

  (fit env) python scripts/stageG_d1203_heldout.py results/stageE/fits/TAG.json [--fit-index best]
-> results/stageG/d1203/heldout_TAG.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from xtcav_gpsr_tuning.fit import eval_loss_chunked  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN_KEYS = ("l1_shift_deg", "l2_shift_deg")


def score(fit, state, heldout, zero_blocks, interp=False):
    F.configure_from_fit(fit)
    F.D1203["heldout"] = heldout
    cfg, cfg_d2, models, tgts, metas, runs_of = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    st = [{k: v for k, v in s.items() if not (k in RUN_KEYS and (heldout or zero_blocks))} for s in state]
    F.load_state(models, st)
    m, t = models[0], tgts[0]
    if heldout or zero_blocks:
        with torch.no_grad():
            m.l1_shift_deg.zero_(), m.l2_shift_deg.zero_()
    if interp:                         # held-out block offsets from the fitted blocks' in time
        sel = json.loads((REPO / F.D1203_SEL).read_text())
        kf = [b["block"] for b in sel if not b["heldout"]]
        kh = [b["block"] for b in sel if b["heldout"]]
        with torch.no_grad():
            for key in RUN_KEYS:
                v = np.interp(kh, kf, np.asarray(state[0][key], float))
                getattr(m, key).copy_(torch.as_tensor(v, dtype=getattr(m, key).dtype))
    ev = eval_loss_chunked(m, t["images"], t["splits"], mask=t["mask"], step_weights=t["weights"], targets_off=t["off"],
                           off_step_weights=t["off_weights"], w_off=float(cfg.get("w_off", 0.1)), chunk=2 * F.CHUNK)
    tv = np.asarray(ev["per_image_tv"], float)          # (2, B): the two streak slots
    with torch.no_grad():
        off_tv = []
        for lo in range(0, m.base.shape[0], F.CHUNK):
            rows = list(range(lo, min(lo + F.CHUNK, m.base.shape[0])))
            _, _, off = m.forward_full(rows=rows)
            off_tv += (off - t["off"][rows]).abs().sum(dim=(-2, -1)).cpu().tolist()
    per_run = {}
    for k, q in enumerate(metas[0]):
        per_run.setdefault(q["run"], []).append(k)
    return {"img": float(ev["img"]), "streaked_tv_mean": float(tv.mean()), "off_tv_mean": float(np.mean(off_tv)),
            "per_run": {r: {"n": len(ix), "streaked_tv": float(tv[:, ix].mean()), "off_tv": float(np.mean(np.asarray(off_tv)[ix]))}
                        for r, ix in per_run.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--fit-index", default="best")
    a = ap.parse_args()
    fit = json.loads(Path(a.fit).read_text())
    i = (min(range(len(fit["fits"])), key=lambda j: fit["fits"][j]["final_img_loss"]) if a.fit_index == "best"
         else int(a.fit_index))
    state = fit["fits"][i]["state"]
    out = {"fit": a.fit, "fit_index": i,
           "fitted_as_fitted": score(fit, state, heldout=False, zero_blocks=False),
           "fitted_zero_blocks": score(fit, state, heldout=False, zero_blocks=True),
           "heldout_zero_blocks": score(fit, state, heldout=True, zero_blocks=True),
           "heldout_interp_blocks": score(fit, state, heldout=True, zero_blocks=True, interp=True)}
    for k in ("fitted_as_fitted", "fitted_zero_blocks", "heldout_zero_blocks", "heldout_interp_blocks"):
        v = out[k]
        print(f"{k:20s} streaked TV {v['streaked_tv_mean']:.3f}  off TV {v['off_tv_mean']:.3f}  "
              + "  ".join(f"{r} {q['streaked_tv']:.3f}/{q['off_tv']:.3f}" for r, q in v["per_run"].items()), flush=True)
    p = REPO / "results/stageG/d1203" / f"heldout_{fit['tag']}.json"
    p.write_text(json.dumps(out, indent=1))
    print(p)


if __name__ == "__main__":
    main()
