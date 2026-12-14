"""Per-step measured and model DTOTR2 images of a D1203 fit, for the notebook figures (12-04): every step of the
fitted blocks (as fitted, and with the block L1 / L2 offsets at 0) and of the held-out blocks (offsets at 0, and
interpolated in time from the fitted blocks' as in stageG_d1203_heldout.py). Both streak signs and TCAV off.

  (fit env) python scripts/stageG_d1203_figdata.py results/stageE/fits/TAG.json [...]
  (fit env) python scripts/stageG_d1203_figdata.py --reanchor-test      (tonight's re-anchor as tested on 12-03 20:00)
-> results/stageG/d1203/figdata/TAG_{fitted,fitted0,heldout0,heldoutI}.npz, reanchor_test.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN_KEYS = ("l1_shift_deg", "l2_shift_deg")
OUT = REPO / "results/stageG/d1203/figdata"


@torch.no_grad()
def images(fit, state, heldout, zero, interp=False):
    F.configure_from_fit(fit)
    F.D1203["heldout"] = heldout
    try:
        _, _, models, tgts, metas, _ = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    finally:
        F.D1203["heldout"] = False
    st = [{k: v for k, v in s.items() if not (k in RUN_KEYS and zero)} for s in state]
    F.load_state(models, st)
    m, t = models[0], tgts[0]
    if zero:
        m.l1_shift_deg.zero_(), m.l2_shift_deg.zero_()
    if interp:
        sel = json.loads((REPO / F.D1203_SEL).read_text())
        kf = [b["block"] for b in sel if not b["heldout"]]
        kh = [b["block"] for b in sel if b["heldout"]]
        for key in RUN_KEYS:
            v = np.interp(kh, kf, np.asarray(state[0][key], float))
            getattr(m, key).copy_(torch.as_tensor(v, dtype=getattr(m, key).dtype))
    B = m.base.shape[0]
    img, off = [], []
    for lo in range(0, B, F.CHUNK):
        rows = list(range(lo, min(lo + F.CHUNK, B)))
        a, _, o = m.forward_full(rows=rows)
        img.append(a.float().cpu()), off.append(o.float().cpu())
    sel = {b["run"]: b for b in json.loads((REPO / F.D1203_SEL).read_text())}
    names = [sel[q["run"]]["steps"][q["step"]]["name"] for q in metas[0]]
    return {"model": torch.cat(img, 1).numpy(), "model_off": torch.cat(off, 0).numpy(),
            "meas": t["images"].float().cpu().numpy(), "meas_off": t["off"].float().cpu().numpy(),
            "run": np.array([q["run"] for q in metas[0]]), "step": np.array([q["step"] for q in metas[0]]),
            "name": np.array(names), "scan_deg": np.array([float(q.get("scan_deg", np.nan)) for q in metas[0]]),
            "l1_shift_deg": m.l1_shift_deg.detach().cpu().numpy(), "l2_shift_deg": m.l2_shift_deg.detach().cpu().numpy(),
            "pixel_m": float(m.s.grid.pixel_m)}


@torch.no_grad()
def reanchor_test():
    """The re-anchor test of 12-04 07:45 (12-03's 20:00 block as a new block N00, tonight_test_B12/): model images at
    block offsets zero, at the L2 scan's best and as re-anchored."""
    td = REPO / "results/stageG/d1203/tonight_test_B12"
    r = json.loads((td / "reanchor_tonight.json").read_text())
    fit = json.loads((REPO / r["fit"]).read_text())
    sel = json.loads((td / "selection_eb.json").read_text())
    for b in sel:                                        # the test folder was renamed after the run
        for k in ("targets", "machine_config"):
            b[k] = str(REPO / b[k].replace("results/stageG/d1203/tonight/", "results/stageG/d1203/tonight_test_B12/"))
    sp = OUT / "reanchor_test_selection.json"
    sp.write_text(json.dumps(sel, indent=1))
    F.configure_from_fit(fit)
    F.D1203_SEL = str(sp)
    F.D1203["heldout"] = False
    _, _, models, tgts, metas, _ = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    m, t = models[0], tgts[0]
    F.load_state(models, [{k: v for k, v in q.items() if k not in RUN_KEYS} for q in fit["fits"][r["fit_index"]]["state"]])
    blk = r["blocks"]["N00"]
    best = r["l2_scan"]["grid"][int(np.argmin(r["l2_scan"]["loss"]))]
    out = {"meas": t["images"].float().cpu().numpy(), "meas_off": t["off"].float().cpu().numpy(),
           "name": np.array([q["name"] for q in sel[0]["steps"]]), "scan_grid": np.array(r["l2_scan"]["grid"]),
           "scan_loss": np.array(r["l2_scan"]["loss"]), "offsets": np.array([[0, 0], [0, best], [blk["l1_offset_deg"], blk["l2_offset_deg"]]])}
    for tag, (l1, l2) in zip(("zero", "scan", "fitted"), out["offsets"]):
        m.l1_shift_deg.fill_(float(l1)), m.l2_shift_deg.fill_(float(l2))
        a, _, o = m.forward_full(rows=list(range(m.base.shape[0])))
        out[f"model_{tag}"], out[f"model_off_{tag}"] = a.float().cpu().numpy(), o.float().cpu().numpy()
        tv = np.abs(out[f"model_{tag}"] - out["meas"]).sum((-2, -1)).mean(0)
        print(f"re-anchor test {tag} (L1 {l1:+.2f}, L2 {l2:+.2f}): streaked TV {tv.mean():.3f}", flush=True)
    np.savez_compressed(OUT / "reanchor_test.npz", **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="*")
    ap.add_argument("--reanchor-test", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.reanchor_test:
        reanchor_test()
    for path in a.fits:
        fit = json.loads(Path(path).read_text())
        i = min(range(len(fit["fits"])), key=lambda j: fit["fits"][j]["final_img_loss"])
        state = fit["fits"][i]["state"]
        for tag, kw in (("fitted", dict(heldout=False, zero=False)), ("fitted0", dict(heldout=False, zero=True)),
                        ("heldout0", dict(heldout=True, zero=True)), ("heldoutI", dict(heldout=True, zero=True, interp=True))):
            d = images(fit, state, **kw)
            tv = np.abs(d["model"] - d["meas"]).sum((-2, -1)).mean(0)
            p = OUT / f"{fit['tag']}_{tag}.npz"
            np.savez_compressed(p, **d)
            print(f"{fit['tag']} {tag}: {len(tv)} steps, streaked TV mean {tv.mean():.3f} -> {p}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
