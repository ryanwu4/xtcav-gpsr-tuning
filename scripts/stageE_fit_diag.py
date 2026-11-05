"""Stage E diagnostic: model vs measured E331 images over each run's FULL L2 scan for one fitted state.

Per streaked run and step (target slot only): image TV, and the streak length (x-rms, time axis) and
height (y-rms, energy axis) of model and measured image. Figure 1: measured / model images at the
first, middle and last fitted step of every run. Figure 2: x-rms vs scan, fitted window shaded.
CPU by default (--device cuda to run beside a fit). The fit's settings (model, frame, session priors, streak bound) come from its
JSON (run_stageE_fit.configure_from_fit). --nominal-streak renders at the nominal TCAV voltage (veff_frac 0);
--reset zeroes the knob pulls, per-run L2 / L1 shifts and scan gains (session offsets kept) (stageE_log 11-05).
Prints the median model / measured x-rms over each run's fitted-window steps.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_fit_diag.py results/stageE/fits/E331_w2.json [--seed S] [--nominal-streak] [--reset]
-> results/stageE/diag/<tag>_s<seed>[_nom][_reset].{json,png}, ..._xrms.png
"""
import argparse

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


def band_xrms(img):
    """[low-y, high-y] x-rms [px] of the two energy bands of one image (ny, nx): the y (energy) projection, smoothed
    2 px, split at its minimum between its two most prominent peaks (the separation feature's split); NaN without
    two peaks. Each lobe's streak length, which the whole-image x-rms mixes with the separation."""
    from scipy import ndimage, signal
    py = ndimage.gaussian_filter1d(img.sum(-1).numpy().astype(float), 2.0)
    pks = signal.find_peaks(py)[0]
    if len(pks) < 2:
        return [float("nan")] * 2
    a, b = np.sort(pks[np.argsort(signal.peak_prominences(py, pks)[0])[::-1][:2]])
    cut = a + int(np.argmin(py[a:b + 1]))
    return [float(rms(img[sl][None], -2)[0]) for sl in (slice(0, cut + 1), slice(cut + 1, None))]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--seed", type=int, default=None, help="restart (default: the best)")
    ap.add_argument("--nominal-streak", action="store_true", help="render at veff_frac = 0")
    ap.add_argument("--reset", action="store_true", help="zero knob pulls, per-run L2 / L1 shifts, scan gains")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fit = json.loads(Path(a.fit).read_text())
    E.configure_from_fit(fit)
    f = (min(fit["fits"], key=lambda q: q["final_img_loss"]) if a.seed is None
         else next(q for q in fit["fits"] if q["seed"] == a.seed))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    _, _, models, tgts, metas, runs_of = E.make_models(fit["sessions"], fit["variant"], "full", a.device, seed=f["seed"])
    E.load_state(models, f["state"])
    k = fit["sessions"].index("E331")
    m, t, meta, runs = models[k], tgts[k], metas[k], runs_of[k]
    if a.reset:
        for p in (m.delta_raw, m.l2_shift_deg, m.l1_shift_deg, m.l2_gain_m1, getattr(m, "delta_sess_raw", None)):
            if p is not None:
                p.zero_()
    if a.nominal_streak and getattr(m, "veff_frac", None) is not None:
        m.veff_frac.zero_()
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
        model, real = torch.cat(model).cpu(), t["images"][s, idx].cpu()
        steps = [meta[i]["step"] for i in idx]
        res[r["run"]] = {"slot": s, "steps": steps, "scan": [meta[i]["scan_deg"] for i in idx],
                         "window": r["window"], "heldout": r["heldout"],
                         "tv": (model - real).abs().sum((-2, -1)).tolist(),
                         "xrms_real": rms(real, -2).tolist(), "xrms_model": rms(model, -2).tolist(),
                         "yrms_real": rms(real, -1).tolist(), "yrms_model": rms(model, -1).tolist(),
                         "band_xrms_real": [band_xrms(im) for im in real], "band_xrms_model": [band_xrms(im) for im in model]}
        w = [steps.index(st) for st in r["window"] if st in steps]
        pick = [w[0], w[len(w) // 2], w[-1]] if w else []
        keep[r["run"]] = [(steps[j], meta[idx[j]]["scan_deg"], real[j].numpy(), model[j].numpy(),
                           res[r["run"]]["tv"][j]) for j in pick]
        d = res[r["run"]]
        wt = [d["tv"][steps.index(st)] for st in r["window"] if st in steps]
        print(f"{r['run']} slot{s}: window TV {np.mean(wt):.3f}; x-rms real/model at window "
              f"{', '.join(f'{d['xrms_real'][j]:.0f}/{d['xrms_model'][j]:.0f}' for j in pick)} px", flush=True)
    ratio = {run: float(np.median([d["xrms_model"][d["steps"].index(st)] / d["xrms_real"][d["steps"].index(st)]
                                   for st in d["window"] if st in d["steps"]])) for run, d in res.items()}
    print("model / measured x-rms, fitted-window median per run: "
          + "  ".join(f"{run} {v:.2f}" for run, v in ratio.items()) + f"  | median over runs {np.median(list(ratio.values())):.2f}")
    for b, lab in ((0, "low-y"), (1, "high-y")):
        br = {run: np.nanmedian([d["band_xrms_model"][d["steps"].index(st)][b] / d["band_xrms_real"][d["steps"].index(st)][b]
                                 for st in d["window"] if st in d["steps"]]) for run, d in res.items()}
        print(f"model / measured {lab} band x-rms, fitted-window median per run: "
              + "  ".join(f"{run} {v:.2f}" for run, v in br.items()) + f"  | median over runs {np.nanmedian(list(br.values())):.2f}")
    tag = f"{fit['tag']}_s{f['seed']}" + ("_nom" if a.nominal_streak else "") + ("_reset" if a.reset else "")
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
