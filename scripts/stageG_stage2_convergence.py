"""Is an all-data surrogate limited by training length, by data, or by particle noise? (Ryan 11-16: "see if anything
is still converging or if more iterations or data would significantly help".) Same beam numbers and plane (XTCAVF)
as scripts/stageG_stage1_surrogate_score.py, on three row sets of the all-data table:
  train      a random sample of the rows the model trained on (N_ROWS, seed 0)
  val        the validation rows (training injector points, rows not trained on)
  holdout    the rows on held-out injector points (all four campaigns)
and two noise floors, on the held-out rows:
  floor_model   two independent 4,096-particle samples of the model against each other
  floor_truth   the two halves (2,048 particles) of the Bmad cloud against each other, scaled by 1 / sqrt(2) to the
                noise of a 4,096-particle cloud
A model sample scored against a Bmad cloud cannot be better than about sqrt(floor_model^2 + floor_truth^2) / sqrt(2)
(each floor is the rms difference of two noisy numbers; a score has one noisy number from each side).
Reading: holdout near the floor = nothing left; train near holdout, both above the floor = the model does not fit
its own rows (longer training / recipe / capacity); train well below holdout = more rows would help.

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_stage2_convergence.py --tag with2abc_tw512
-> results/stageG/stage1/surrogate/<tag>_convergence.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from twobunch_cnf.dataset import SCALER_KEYS, TwoBunchFlowDataset
from twobunch_cnf.model import load_flow

XG = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score", XG / "scripts" / "stageG_stage1_surrogate_score.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
TABLE = S.TB / "processed/energyfb_stage1_2abc_mfff_P4096_2026-11-14.h5"
N_ROWS = 1200
KEYS = list(S.ABS) + [f"{b}_{q}" for b in ("drive", "witness") for q in S.REL]


def numbers(d, w):
    o = S.observables_with_core(*S.to_xtcavf(d, w))
    return {k: o[k].double().cpu().numpy() for k in KEYS}


def error(a, b):
    """rms difference of two sets of numbers per quantity, in the score's units (um, urad, MeV; relative for sizes)."""
    out = {}
    for k in KEYS:
        if k in S.ABS:
            out[k] = float(S.ABS[k] * np.sqrt(np.mean((a[k] - b[k]) ** 2)))
        else:
            out[k] = float(np.exp(np.sqrt(np.mean((np.log(np.abs(a[k])) - np.log(np.abs(b[k]))) ** 2))) - 1)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dev = "cuda"
    model = load_flow(str(S.TB / f"trained/energyfb_stage1_mfff_{a.tag}_{S.D}/checkpoints/final_ema.ckpt"), map_location=dev).to(dev).eval()
    ds = TwoBunchFlowDataset(str(TABLE), scaler={k: getattr(model, k).detach().cpu().tolist() for k in SCALER_KEYS})
    roles = json.loads(Path(str(TABLE)[:-3] + "_roles.json").read_text())["roles"]
    with h5py.File(TABLE) as h:
        camp = str(h.attrs["campaigns"]).split(",")
        role = np.array([roles.get(f"{camp[c]}/{i}", "") for c, i in zip(h["campaign"][...], h["idx"][...])])
        hold = h["holdout"][...].astype(bool)
    ok = ds.drive_density.numpy() & ds.witness_density.numpy()
    rng = np.random.default_rng(0)
    tr = np.flatnonzero((role == "train") & ok)
    sets = {"train": np.sort(rng.choice(tr, N_ROWS, replace=False)), "val": np.flatnonzero((role == "val") & ok), "holdout": np.flatnonzero(hold & ok)}
    sc = {0: (model.drive_mean, model.drive_std), 1: (model.witness_mean, model.witness_std)}
    g = torch.Generator(device=dev).manual_seed(0)
    res = {"tag": a.tag, "table": TABLE.name, "n": {k: int(len(v)) for k, v in sets.items()}}
    for name, use in sets.items():
        acc = {}
        for i0 in range(0, len(use), 32):
            idx = use[i0:i0 + 32]
            k = ds.knobs[idx].to(dev)
            td, tw = ds.drive[idx].to(dev) * sc[0][1] + sc[0][0], ds.witness[idx].to(dev) * sc[1][1] + sc[1][0]
            parts = {"pred": numbers(model.sample_bunch(k, 0, S.N_SAMPLE, generator=g), model.sample_bunch(k, 1, S.N_SAMPLE, generator=g)), "true": numbers(td, tw)}
            if name == "holdout":
                parts["pred2"] = numbers(model.sample_bunch(k, 0, S.N_SAMPLE, generator=g), model.sample_bunch(k, 1, S.N_SAMPLE, generator=g))
                p = torch.randperm(td.shape[1], generator=g, device=dev); h1, h2 = p[: td.shape[1] // 2], p[td.shape[1] // 2:]
                parts["half1"], parts["half2"] = numbers(td[:, h1], tw[:, h1]), numbers(td[:, h2], tw[:, h2])
            for kk, v in parts.items():
                for q, x in v.items():
                    acc.setdefault(kk, {}).setdefault(q, []).append(x)
        cat = {kk: {q: np.concatenate(x) for q, x in v.items()} for kk, v in acc.items()}
        res[name] = error(cat["pred"], cat["true"])
        if name == "holdout":
            res["floor_model"] = error(cat["pred"], cat["pred2"])
            res["floor_truth"] = {q: v / np.sqrt(2) for q, v in error(cat["half1"], cat["half2"]).items()}
            res["floor"] = {q: float(np.sqrt(res["floor_model"][q] ** 2 + res["floor_truth"][q] ** 2) / np.sqrt(2)) for q in KEYS}
    (XG / "results/stageG/stage1/surrogate" / f"{a.tag}_convergence.json").write_text(json.dumps(res, indent=1))
    print(f"{a.tag}: rows {res['n']}")
    print(f"{'quantity':26s} {'floor':>8s} {'train':>8s} {'val':>8s} {'holdout':>8s}")
    for q in KEYS:
        f = (lambda v: f"{v:8.1f}") if q in S.ABS else (lambda v: f"{100 * v:7.1f}%")
        print(f"{q:26s} {f(res['floor'][q])} {f(res['train'][q])} {f(res['val'][q])} {f(res['holdout'][q])}")


if __name__ == "__main__":
    main()
