"""Re-anchor a D1203 fitted state on new step records (Ryan 12-04: at the start of the slice-BPM block, fit only the
block's L1 and L2 offsets to its first 5-6 deploy step records, everything else frozen at the 12-03 fit).

The new block(s) come from stageG_d1203_targets.py --one-block (a selection.json of fitted blocks). The model is the
fit's (F.configure_from_fit), built on that selection, with the fit's state loaded minus the per-block offsets; every
parameter except the block's l1_shift_deg / l2_shift_deg is frozen. The offsets start at 0 (= the 12-03 session mean;
12-03's block offsets are zero mean). First a scan of the L2 offset (-4 .. +4 deg in 0.5, L1 offset 0), then both
from the scan's best (L-BFGS with a strong-Wolfe line search, default, or Adam as the fit), on the fit's own loss (run_stageE_fit.chunk_loss: image L1 distance, charge split, off images
w_off) plus its prior N(0, 2 deg) x lambda on the offsets, clamped at +-4 deg (the fit's 2-sigma limit).
Reported: offsets; streaked TV (mean of the two signs) and off TV per step at offset 0, at the scan's best and fitted;
the effective L2 = gain x (block median PDES + 45) + L2 offset and the effective L1 = block median readback + L1 offset
against the fit's 12-03 blocks (the session offsets and l2_ref are common to both); measured vs model images at 3 steps.

  (fit env) python scripts/stageG_d1203_reanchor.py results/stageE/fits/D1203_H_r1.json \\
      results/stageG/d1203/reanchor_1204/selection.json [--opt lbfgs|adam] [--fit-index best] [--tag N00]
-> <out-dir>/reanchor_<tag>.json, reanchor_<tag>.png   (out-dir default results/stageG/d1203)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN_KEYS = ("l1_shift_deg", "l2_shift_deg")


def loss(m, t, cfg, chunk, lam, sigma, grad):
    """The fit's data loss over all rows (backward per chunk when grad) + its offset prior; returns the float."""
    B = m.base.shape[0]
    w_q, w_off = float(cfg.get("w_charge_split", 0.1)), float(cfg.get("w_off", 0.1))
    tot = 0.0
    for lo in range(0, B, chunk):
        rows = list(range(lo, min(lo + chunk, B)))
        if grad:
            l = F.chunk_loss(m, t, rows, B, w_q, w_off)
            l.backward()
        else:
            with torch.no_grad():
                l = F.chunk_loss(m, t, rows, B, w_q, w_off)
        tot += float(l.detach())
    pen = lam * (((m.l1_shift_deg / sigma) ** 2).sum() + ((m.l2_shift_deg / sigma) ** 2).sum())
    if grad:
        pen.backward()
    return tot + float(pen.detach())


@torch.no_grad()
def tvs(m, t, chunk):
    """Per step: streaked TV (mean of the two slots, steps with a target in the slot) and off TV."""
    B = m.base.shape[0]
    st, off = [], []
    for lo in range(0, B, chunk):
        rows = list(range(lo, min(lo + chunk, B)))
        imgs, _, o = m.forward_full(rows=rows)
        d = (imgs - t["images"][:, rows]).abs().sum(dim=(-2, -1))            # (2, rows)
        w = (t["weights"][:, rows] > 0).to(d.dtype)
        st += ((d * w).sum(0) / w.sum(0).clamp(min=1)).cpu().tolist()
        off += (o - t["off"][rows]).abs().sum(dim=(-2, -1)).cpu().tolist()
    return np.array(st), np.array(off)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit")
    ap.add_argument("selection", help="selection.json of the new block(s) (stageG_d1203_targets.py --one-block)")
    ap.add_argument("--fit-index", default="best")
    ap.add_argument("--opt", choices=["lbfgs", "adam"], default="lbfgs")
    ap.add_argument("--iters", type=int, default=None, help="Adam iterations (150) or L-BFGS evaluations (25)")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=3, help="rows per forward with gradients (GPU memory)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default="results/stageG/d1203")
    ap.add_argument("--sigma-deg", type=float, default=2.0,
                    help="prior sigma of the new block's L1 / L2 offsets (clamped at 2 sigma); 2 deg as the 12-03 PDES fit's "
                         "blocks, whatever the fit's own block prior (the energy-budget fit's is 0.5)")
    ap.add_argument("--l0b-shift-deg", type=float, default=0.0,
                    help="add this to the model's L0B phase on every step (12-04 evening: L0B read 5 deg lower than on 12-03)")
    a = ap.parse_args()
    t_start = time.time()
    fit = json.loads((REPO / a.fit).read_text())
    i = (min(range(len(fit["fits"])), key=lambda j: fit["fits"][j]["final_img_loss"]) if a.fit_index == "best"
         else int(a.fit_index))
    state = fit["fits"][i]["state"]
    sel_path = (REPO / a.selection).resolve()
    sel = json.loads(sel_path.read_text())
    tag = a.tag or f"{sel_path.parent.name}_{fit['tag']}"
    F.configure_from_fit(fit)
    ref_sel = json.loads((REPO / fit.get("d1203", {}).get("sel", F.D1203_SEL)).read_text())   # the fit's 12-03 blocks
    F.D1203_SEL = str(sel_path)        # read as REPO / D1203_SEL: an absolute path stays itself
    F.D1203["heldout"] = False
    cfg, cfg_d2, models, tgts, metas, runs_of = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    m, t, meta = models[0], tgts[0], metas[0]
    F.load_state(models, [{k: v for k, v in s.items() if k not in RUN_KEYS} for s in state])
    for p in m.parameters():
        p.requires_grad_(False)
    if a.l0b_shift_deg:
        keys0 = list(m.s.norm["knob_keys"])
        j = keys0.index("L0BPhaseSet")
        span = float(m.s.norm["knob_high"][j]) - float(m.s.norm["knob_low"][j])
        with torch.no_grad():
            m.base[:, j] += a.l0b_shift_deg / span
        print(f"L0B phase shifted by {a.l0b_shift_deg:+.2f} deg on every step", flush=True)
    with torch.no_grad():
        m.l1_shift_deg.zero_(), m.l2_shift_deg.zero_()
    m.l1_shift_deg.requires_grad_(True), m.l2_shift_deg.requires_grad_(True)
    sigma = float(a.sigma_deg)
    lam = float(F.LAMBDA_REACH or cfg_d2["lambda_reach"])
    chunk_ng = 2 * a.chunk
    t_built = time.time()
    print(f"model built ({t_built - t_start:.0f} s): {m.base.shape[0]} steps in {len(sel)} block(s) "
          f"{[b['run'] for b in sel]}, fit {fit['tag']} start {i}", flush=True)
    tv0, off0 = tvs(m, t, chunk_ng)
    # 1. L2 offset scan, L1 offset 0
    grid = np.arange(-4.0, 4.0 + 1e-9, 0.5)
    scan = []
    for v in grid:
        with torch.no_grad():
            m.l2_shift_deg.fill_(float(v))
        scan.append(loss(m, t, cfg, chunk_ng, lam, sigma, grad=False))
        print(f"  L2 offset {v:+5.1f}: loss {scan[-1]:.4f}", flush=True)
    best = float(grid[int(np.argmin(scan))])
    with torch.no_grad():
        m.l2_shift_deg.fill_(best)
    tv_s, off_s = tvs(m, t, chunk_ng)
    t_scan = time.time()
    print(f"scan best L2 offset {best:+.1f} ({t_scan - t_built:.0f} s); streaked TV {tv0.mean():.3f} -> {tv_s.mean():.3f}",
          flush=True)
    # 2. both offsets from the scan's best
    params = [m.l1_shift_deg, m.l2_shift_deg]
    hist = []

    def show(it):
        print(f"  {a.opt} {it:4d}: loss {hist[-1]:.4f}  L1 {m.l1_shift_deg.detach().cpu().numpy().round(3)}  "
              f"L2 {m.l2_shift_deg.detach().cpu().numpy().round(3)}  ({time.time() - t_scan:.0f} s)", flush=True)
    if a.opt == "adam":
        iters = a.iters or 150
        opt = torch.optim.Adam(params, lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=a.lr * 0.05)
        for it in range(iters):
            opt.zero_grad()
            hist.append(loss(m, t, cfg, a.chunk, lam, sigma, grad=True))
            opt.step()
            sched.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(-2.0 * sigma, 2.0 * sigma)
            if it % 10 == 0 or it == iters - 1:
                show(it)
    else:                              # two smooth parameters: a quasi-Newton step per evaluation or two
        iters = a.iters or 25
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, max_eval=iters, history_size=10,
                                tolerance_grad=1e-6, tolerance_change=1e-6, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            hist.append(loss(m, t, cfg, a.chunk, lam, sigma, grad=True))
            show(len(hist) - 1)
            return torch.tensor(hist[-1], dtype=torch.float64)
        opt.step(closure)
        with torch.no_grad():
            for p in params:
                p.clamp_(-2.0 * sigma, 2.0 * sigma)
    tv1, off1 = tvs(m, t, chunk_ng)
    l1o = m.l1_shift_deg.detach().cpu().numpy().tolist()
    l2o = m.l2_shift_deg.detach().cpu().numpy().tolist()
    gain = float((1.0 + m.l2_gain_minus1().detach()).cpu().reshape(-1)[0])
    # effective phases against the fit's 12-03 blocks (the same definition on both)
    ref_blocks = [b for b in ref_sel if not b["heldout"]]
    st = state[0]
    def scan_med(b):                   # the block's median L2 scan value: PDES + 45, or the energy-budget phase (option A)
        return float(np.median(json.loads(Path(b["machine_config"]).read_text())["L2_scan_vals_deg"]))
    ref_eff_l2 = [gain * scan_med(b) + float(o) for b, o in zip(ref_blocks, st["l2_shift_deg"])]
    ref_eff_l1 = [float(np.median([s["L1"] for s in b["steps"]])) + float(o) for b, o in zip(ref_blocks, st["l1_shift_deg"])]
    # the model's own L1 / L2 phases per step (deg), as the slice-BPM response grid gives them (slicebpm_runtime.py init
    # --l1-deg / --l2-deg take the block's medians)
    with torch.no_grad():
        kn = m.knobs().detach().cpu().numpy()
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (np.array(m.s.norm[q], float) for q in ("knob_low", "knob_high"))
    mph = {nm: lo[keys.index(nm)] + kn[:, keys.index(nm)] * (hi - lo)[keys.index(nm)] for nm in ("L1PhaseSet", "L2PhaseSet")}
    blocks = {}
    for k, b in enumerate(sel):
        ix = [j for j, q in enumerate(meta) if q["run"] == b["run"]]
        pd = scan_med(b) - 45.0
        l1 = float(np.median([s["L1"] for s in b["steps"]]))
        blocks[b["run"]] = {"n_steps": len(ix), "l1_offset_deg": l1o[k], "l2_offset_deg": l2o[k], "l2_scan_median_deg": pd + 45.0,
                            "l1_readback_median": l1, "effective_l2_deg": gain * (pd + 45.0) + l2o[k],
                            "effective_l1_deg": l1 + l1o[k],
                            "model_l1_deg": float(np.median(mph["L1PhaseSet"][ix])),
                            "model_l2_deg": float(np.median(mph["L2PhaseSet"][ix])),
                            "streaked_tv": {"offset0": float(tv0[ix].mean()), "scan": float(tv_s[ix].mean()),
                                            "fitted": float(tv1[ix].mean())},
                            "off_tv": {"offset0": float(off0[ix].mean()), "scan": float(off_s[ix].mean()),
                                       "fitted": float(off1[ix].mean())},
                            "floors_streaked_median": float(np.nanmedian([[s["floor_plus"], s["floor_neg"]] for s in b["steps"]]))}
    wall = time.time() - t_start
    out = {"fit": a.fit, "fit_index": i, "l0b_shift_deg": a.l0b_shift_deg, "selection": str(sel_path), "optimizer": a.opt, "gain": gain, "l2_scan": {"grid": grid.tolist(), "loss": scan,
           "best": best}, "loss_hist": hist, "blocks": blocks,
           "steps": [{"run": q["run"], "step": q["step"], "tv_offset0": float(tv0[j]), "tv_scan": float(tv_s[j]),
                      "tv_fitted": float(tv1[j]), "off_tv_offset0": float(off0[j]), "off_tv_fitted": float(off1[j])}
                     for j, q in enumerate(meta)],
           "ref_1203": {"effective_l2_deg": dict(zip([b["run"] for b in ref_blocks], ref_eff_l2)),
                        "effective_l1_deg": dict(zip([b["run"] for b in ref_blocks], ref_eff_l1)),
                        "effective_l2_range": [min(ref_eff_l2), max(ref_eff_l2)],
                        "effective_l1_range": [min(ref_eff_l1), max(ref_eff_l1)]},
           "wall_s": wall}
    od = REPO / a.out_dir
    od.mkdir(parents=True, exist_ok=True)
    (od / f"reanchor_{tag}.json").write_text(json.dumps(out, indent=1))
    for r, b in blocks.items():
        print(f"{r}: L1 offset {b['l1_offset_deg']:+.2f}, L2 offset {b['l2_offset_deg']:+.2f} deg; streaked TV "
              f"{b['streaked_tv']['offset0']:.3f} (offset 0) -> {b['streaked_tv']['scan']:.3f} (scan) -> "
              f"{b['streaked_tv']['fitted']:.3f} (floor {b['floors_streaked_median']:.3f}); off TV "
              f"{b['off_tv']['offset0']:.3f} -> {b['off_tv']['fitted']:.3f}; effective L2 {b['effective_l2_deg']:+.2f} "
              f"(12-03 blocks {min(ref_eff_l2):+.2f} .. {max(ref_eff_l2):+.2f}), effective L1 {b['effective_l1_deg']:+.2f} "
              f"(12-03 {min(ref_eff_l1):+.2f} .. {max(ref_eff_l1):+.2f})", flush=True)
        print(f"  model phases (block median): L1 {b['model_l1_deg']:.2f}, L2 {b['model_l2_deg']:.2f} deg -> "
              f"slicebpm_runtime.py init ... --l1-deg {b['model_l1_deg']:.2f} --l2-deg {b['model_l2_deg']:.2f}", flush=True)
    # measured vs model at 3 steps (first, middle, last)
    rows = sorted({0, m.base.shape[0] // 2, m.base.shape[0] - 1})
    with torch.no_grad():
        imgs, _, off = m.forward_full(rows=rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 6, figsize=(15, 2.6 * len(rows)), constrained_layout=True, squeeze=False)
    for i_r, r in enumerate(rows):
        pairs = [(t["images"][0, r], imgs[0, i_r], "slot +1"), (t["images"][1, r], imgs[1, i_r], "slot -1"),
                 (t["off"][r], off[i_r], "off")]
        for j, (mt, md, nm) in enumerate(pairs):
            tv = float((mt - md).abs().sum())
            for k, (im, who) in enumerate(((mt, "meas"), (md, "model"))):
                axx = ax[i_r, 2 * j + k]
                axx.imshow(im.cpu().numpy(), aspect="auto", cmap="viridis")
                axx.set_xticks([]), axx.set_yticks([])
                axx.set_title(f"{meta[r]['run']} step {meta[r]['step']} {nm} {who}" + (f" TV {tv:.2f}" if k else ""), fontsize=7)
    fig.savefig(od / f"reanchor_{tag}.png", dpi=80)
    print(f"{od / f'reanchor_{tag}.json'}  (wall {wall:.0f} s: build {t_built - t_start:.0f}, scan {t_scan - t_built:.0f}, "
          f"fit {time.time() - t_scan:.0f})", flush=True)


if __name__ == "__main__":
    main()
