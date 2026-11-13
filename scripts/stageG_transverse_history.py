"""Have the surrogates always been this bad in the transverse plane? (Ryan 11-12.) The stage-1 scorer's quantities
(stageG_stage1_surrogate_score.py) for older models on their own unseen rows, beside the new-frame models.

  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 python scripts/stageG_transverse_history.py [--trees]
-> results/stageG/stage1/transverse_history.txt / .json

Each model is scored on its own table's validation rows (the split its training used: twobunch_cnf's group split
with the run's role map) and on the table's pre-registered held-out rows, sampled clouds against the Bmad clouds at
the model's output plane. Beside each error: what predicting the training median would give ("no skill"), and the
skill = 1 - (error / no-skill error)^2 (1 perfect, 0 no better than the median). --trees adds a gradient-boosted
regression trained on the same training rows (what a plain regression gets from the same data).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from twobunch_cnf.dataset import SCALER_KEYS, TwoBunchFlowDataModule
from twobunch_cnf.model import load_flow

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageG_stage1_surrogate_score as G  # noqa: E402

TB = G.TB
OUT = G.XG / "results" / "stageG" / "stage1"
S1 = "processed/energyfb_stage1_mfff_P4096_2026-11-11"
MODELS = [  # plain name, checkpoint, table, role map, output plane, training rows / steps (for the table)
    ("Old-frame from-scratch model (XTCAVF)", "trained/xtcav24f_scratch_2026-11-05/checkpoints/final_ema.ckpt", "processed/xtcav24f_pool_P4096_2026-11-05", "processed/role_map_ftc_s0_2026-10-16.json", "XTCAVF"),
    ("Warm-started control (XTCAVF)", "trained/xtcav24f_C_B3w2f_2026-11-05/checkpoints/final_ema.ckpt", "processed/xtcav24f_pool_P4096_2026-11-05", "processed/role_map_ftc_s0_2026-10-16.json", "XTCAVF"),
    ("Old-frame from-scratch MFFF model", "trained/xtcav24g_mfff_scratch200_2026-11-06/checkpoints/final_ema.ckpt", "processed/xtcav24g_mfff_bc20_P4096_2026-11-06s", "processed/xtcav24g_mfff_bc20_P4096_2026-11-06_roles.json", "MFFF"),
    ("New frame, stage 1, 18,500 steps", "trained/energyfb_stage1_mfff_full_2026-11-11/checkpoints/final_ema.ckpt", S1, S1 + "_roles.json", "MFFF"),
    ("New frame, stage 1, 74,000 steps", "trained/energyfb_stage1_mfff_full_long_2026-11-11/checkpoints/final_ema.ckpt", S1, S1 + "_roles_full_long.json", "MFFF"),
]
QUANT = [("spacing [um]", "bunch_spacing", 1e6, False), ("x offset between bunches [um]", "x_offset", 1e6, False), ("x angle offset [urad]", "xp_offset", 1e6, False),
         ("y offset between bunches [um]", "y_offset", 1e6, False), ("drive bunch length", "drive_sigma_z", 1, True), ("witness bunch length", "witness_sigma_z", 1, True),
         ("drive x size", "drive_sigma_x", 1, True), ("witness x size", "witness_sigma_x", 1, True), ("drive y size", "drive_sigma_y", 1, True), ("witness y size", "witness_sigma_y", 1, True),
         ("drive x core emittance", "drive_core_emit_x", 1, True), ("witness x core emittance", "witness_core_emit_x", 1, True),
         ("drive y core emittance", "drive_core_emit_y", 1, True), ("witness y core emittance", "witness_core_emit_y", 1, True)]


@torch.no_grad()
def observables(model, ds, rows, dev, pred, batch=32, n=4096):
    sc = {0: (model.drive_mean, model.drive_std), 1: (model.witness_mean, model.witness_std)}
    out = {}
    g = torch.Generator(device=dev).manual_seed(0)
    for i0 in range(0, len(rows), batch):
        idx = rows[i0:i0 + batch]
        if pred:
            k = ds.knobs[idx].to(dev)
            o = G.observables_with_core(model.sample_bunch(k, 0, n, generator=g), model.sample_bunch(k, 1, n, generator=g))
        else:
            o = G.observables_with_core(ds.drive[idx].to(dev) * sc[0][1] + sc[0][0], ds.witness[idx].to(dev) * sc[1][1] + sc[1][0])
        for _, key, _, _ in QUANT:
            out.setdefault(key, []).append(o[key].double().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="substrings of the model names to score (default: all)")
    ap.add_argument("--out", default="transverse_history")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L, res = [], {}
    for name, ckpt, table, roles, plane in MODELS:
        if a.only and not any(o in name for o in a.only):
            continue
        if not (TB / ckpt).exists():
            L.append(f"== {name}: not finished"); continue
        model = load_flow(str(TB / ckpt), map_location=dev).to(dev).eval()
        dm = TwoBunchFlowDataModule(processed_h5=str(TB / (table + ".h5")), batch_size=64, num_workers=0, split="group",
                                    orig_split=json.loads((TB / roles).read_text())["roles"],
                                    scaler={k: getattr(model, k).detach().cpu().tolist() for k in SCALER_KEYS})
        dm.setup(); ds = dm.full
        ok = (ds.drive_density & ds.witness_density).numpy()
        sets = {"validation": np.array([i for i in dm.val.indices if ok[i]]), "held-out": np.array([i for i in dm.test.indices if ok[i]])}
        tr = np.array([i for i in dm.train.indices if ok[i]])
        t_tr = observables(model, ds, tr[:: max(1, len(tr) // 3000)], dev, pred=False)       # training medians for the no-skill reference
        L.append(f"== {name} (output plane {plane}; {len(dm.train.indices):,} training rows, {ds.knobs.shape[1]} inputs)")
        res[name] = {"plane": plane, "n_train": len(dm.train.indices), "sets": {}}
        trees = {}
        if a.trees:
            from sklearn.ensemble import HistGradientBoostingRegressor
            sub = tr[:: max(1, len(tr) // 12000)]; t_sub = observables(model, ds, sub, dev, pred=False); X = ds.knobs.numpy()
            for label, key, unit, rel in QUANT:
                if key in ("x_offset", "drive_sigma_x", "drive_core_emit_x", "bunch_spacing"):
                    y = np.log(np.abs(t_sub[key])) if rel else unit * t_sub[key]
                    trees[key] = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X[sub], y)
        for sname, rows in sets.items():
            if len(rows) == 0: continue
            p, t = observables(model, ds, rows, dev, pred=True), observables(model, ds, rows, dev, pred=False)
            L.append(f"  -- {sname} rows ({len(rows)}): error | no-skill error | skill | rank correlation with Bmad" + (" | trees" if trees else ""))
            res[name]["sets"][sname] = {"n": int(len(rows))}
            for label, key, unit, rel in QUANT:
                if rel:
                    e = np.log(np.abs(p[key]) / np.abs(t[key])); base = np.log(np.abs(t[key])) - np.median(np.log(np.abs(t_tr[key])))
                    f = lambda v: f"{100 * (np.exp(v) - 1):5.0f} %"
                else:
                    e = unit * (p[key] - t[key]); base = unit * (t[key] - np.median(t_tr[key])); f = lambda v: f"{v:7.1f}"
                rms, b = float(np.sqrt(np.mean(e**2))), float(np.sqrt(np.mean(base**2))); skill = 1 - (rms / b) ** 2
                from scipy.stats import spearmanr
                rk = float(spearmanr(p[key], t[key]).statistic)
                line = f"     {label:32s} {f(rms)} | {f(b)} | {skill:+.2f} | {rk:+.2f}"
                rec = {"rms": rms, "no_skill": b, "skill": skill, "relative": rel, "spearman": rk}
                if key in trees:
                    yt = np.log(np.abs(t[key])) if rel else unit * t[key]
                    tr_rms = float(np.sqrt(np.mean((trees[key].predict(ds.knobs.numpy()[rows]) - yt) ** 2))); rec["trees"] = tr_rms
                    line += f" | {f(tr_rms)} (skill {1 - (tr_rms / b) ** 2:+.2f})"
                L.append(line); res[name]["sets"][sname][key] = rec
        del model, dm, ds
        torch.cuda.empty_cache()
        (OUT / f"{a.out}.txt").write_text("\n".join(L) + "\n"); (OUT / f"{a.out}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
