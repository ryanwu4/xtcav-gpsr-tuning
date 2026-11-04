"""Stage E diagnostic: model vs measured E331 images over each run's FULL L2 scan for one fitted state.

Per streaked run and step (target slot only): image TV, and the streak length (x-rms, time axis) and
height (y-rms, energy axis) of model and measured image. Figure 1: measured / model images at the
first, middle and last fitted step of every run. Figure 2: x-rms vs scan, fitted window shaded.
CPU only (GPU 0 runs the queue).

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_fit_diag.py results/stageE/fits/E331_w2.json [seed]
-> results/stageE/diag/<tag>_s<seed>.{json,png}, <tag>_s<seed>_xrms.png
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402


def rms(im, axis):
    p = im.sum(axis)                                   # axis -2: x profile, -1: y profile
    x = torch.arange(p.shape[-1], dtype=p.dtype)
    w = p.sum(-1, keepdim=True).clamp_min(1e-30)
    c = (p * x).sum(-1, keepdim=True) / w
    return torch.sqrt((p * (x - c) ** 2).sum(-1, keepdim=True) / w).squeeze(-1)


@torch.no_grad()
def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    E.MODEL, E.RUN_GAIN, E.BEAM_FRAME = fit["model"], fit["run_gain"], fit.get("beam_frame", False)
    f = (min(fit["fits"], key=lambda q: q["final_img_loss"]) if len(sys.argv) < 3
         else next(q for q in fit["fits"] if q["seed"] == int(sys.argv[2])))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    _, _, models, tgts, metas, runs_of = E.make_models(fit["sessions"], fit["variant"], "full", "cpu", seed=f["seed"])
    E.load_state(models, f["state"])
    k = fit["sessions"].index("E331")
    m, t, meta, runs = models[k], tgts[k], metas[k], runs_of[k]
    res, keep = {}, {}
    for r in runs:
        if r["off_only"]:
            continue
        idx = [i for i, q in enumerate(meta) if q["run"] == r["run"]]
        s = 0 if float(t["images"][0, idx].sum()) > 0 else 1
        model = []
        for lo in range(0, len(idx), E.CHUNK):
            imgs, _, _ = m.forward_full(rows=idx[lo:lo + E.CHUNK])
            model.append(imgs[s])
        model, real = torch.cat(model), t["images"][s, idx]
        steps = [meta[i]["step"] for i in idx]
        res[r["run"]] = {"slot": s, "steps": steps, "scan": [meta[i]["scan_deg"] for i in idx],
                         "window": r["window"], "heldout": r["heldout"],
                         "tv": (model - real).abs().sum((-2, -1)).tolist(),
                         "xrms_real": rms(real, -2).tolist(), "xrms_model": rms(model, -2).tolist(),
                         "yrms_real": rms(real, -1).tolist(), "yrms_model": rms(model, -1).tolist()}
        w = [steps.index(st) for st in r["window"] if st in steps]
        pick = [w[0], w[len(w) // 2], w[-1]] if w else []
        keep[r["run"]] = [(steps[j], meta[idx[j]]["scan_deg"], real[j].numpy(), model[j].numpy(),
                           res[r["run"]]["tv"][j]) for j in pick]
        d = res[r["run"]]
        wt = [d["tv"][steps.index(st)] for st in r["window"] if st in steps]
        print(f"{r['run']} slot{s}: window TV {np.mean(wt):.3f}; x-rms real/model at window "
              f"{', '.join(f'{d['xrms_real'][j]:.0f}/{d['xrms_model'][j]:.0f}' for j in pick)} px", flush=True)
    tag = f"{fit['tag']}_s{f['seed']}"
    out = E.OUT / "diag"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(len(keep), 6, figsize=(15, 1.45 * len(keep)), squeeze=False)
    for i, (run, picks) in enumerate(keep.items()):
        for j, (st, sv, re_, mo, tv) in enumerate(picks):
            vmax = float(np.percentile(re_, 99.7))
            for c, (im, lab) in enumerate(((re_, "measured"), (mo, f"model TV {tv:.2f}"))):
                a = ax[i, 2 * j + c]
                a.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
                a.set_xticks([]), a.set_yticks([])
                a.set_title(f"{run} step {st} ({sv:+.2f}) {lab}" if c == 0 else lab, fontsize=7)
    fig.suptitle(f"{fit['tag']} seed {f['seed']}: first / middle / last fitted step per run", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{tag}.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(3, 4, figsize=(15, 9), squeeze=False)
    for a, (run, d) in zip(ax.flat, res.items()):
        sv = np.asarray(d["scan"])
        for st in d["window"]:
            if st in d["steps"]:
                x = sv[d["steps"].index(st)]
                a.axvspan(x - 0.125, x + 0.125, color="#d7f0dd", lw=0)
        a.plot(sv, d["xrms_real"], "o", ms=3, color="#22262E", label="measured")
        a.plot(sv, d["xrms_model"], "-", color="#2a78d6", lw=1.5, label="model")
        a.set_title(f"{run} (slot {d['slot']})", fontsize=9)
        a.tick_params(labelsize=7)
    ax.flat[0].legend(fontsize=7, frameon=False)
    fig.supxlabel("L2 scan value [deg]", fontsize=9)
    fig.supylabel("image x-rms (time axis) [px]", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_xrms.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
