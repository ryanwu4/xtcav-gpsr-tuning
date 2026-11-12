"""Scaling study, companion check (11-12): can a plain regression predict the transverse beam numbers at MFFF from
the 35 inputs, on the same training subsets and held-out injector points as the stage-1 surrogates? Separates "the
quantity is hard to learn from this many rows" from "the flow's recipe does not learn it".

  OMP_NUM_THREADS=32 python scripts/stageG_stage1_transverse_standin.py -> results/stageG/stage1/transverse_standin.txt / .json
Targets from the table's Bmad clouds (as stageG_stage1_surrogate_score.py): spacing, drive-minus-witness offsets
x, x', y, per-bunch x size and 90 %-core x emittance (log). Model: gradient-boosted trees on the 35 inputs, and the
same on the inputs plus all pairwise products of the 21 linac / BC20 inputs (the offsets are products of mover
offsets, sextupole strengths and energy to first order). Error = rms on the 287 held-out rows; for scale, the rms
of predicting the training median.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageG_stage1_surrogate_score as G  # noqa: E402

T = G.TB / "processed/energyfb_stage1_mfff_P4096_2026-11-11"
OUT = G.XG / "results" / "stageG" / "stage1"
TAGS = ["eighth", "quarter", "half", "full"]


def main():
    with h5py.File(str(T) + ".h5") as h:
        idx, hold, knobs = h["idx"][...], h["holdout"][...].astype(bool), h["knobs"][...].astype(np.float64)
        ok = h["drive_density"][...].astype(bool) & h["witness_density"][...].astype(bool)
        obs = {}
        for i0 in range(0, len(idx), 256):
            o = G.observables_with_core(torch.as_tensor(h["drive_parts"][i0:i0 + 256]).double(), torch.as_tensor(h["witness_parts"][i0:i0 + 256]).double())
            for k, v in o.items(): obs.setdefault(k, []).append(v.numpy())
    obs = {k: np.concatenate(v) for k, v in obs.items()}
    norm = json.loads(Path(str(T) + "_norm.json").read_text()); lo, hi = np.array(norm["knob_low"]), np.array(norm["knob_high"])
    X = (knobs - lo) / (hi - lo); nl = norm["knob_keys"].index("L0BPhaseSet")          # the first nl inputs are the linac / BC20 ones
    Xc = X - 0.5; X2 = np.column_stack([X] + [Xc[:, i] * Xc[:, j] for i in range(nl) for j in range(i, nl)])
    targets = {"spacing [um]": 1e6 * obs["bunch_spacing"], "x offset [um]": 1e6 * obs["x_offset"], "x angle offset [urad]": 1e6 * obs["xp_offset"], "y offset [um]": 1e6 * obs["y_offset"],
               "drive x size [log]": np.log(obs["drive_sigma_x"]), "witness x size [log]": np.log(obs["witness_sigma_x"]),
               "drive x core emittance [log]": np.log(obs["drive_core_emit_x"]), "witness x core emittance [log]": np.log(obs["witness_core_emit_x"])}
    te = hold & ok
    L, res = [f"Tree stand-in on the stage-1 table: error on the {int(te.sum())} held-out rows against the training subset (eighth / quarter / half / full); [log] targets as relative error"], {}
    for name, y in targets.items():
        rel = name.endswith("[log]"); fmt = (lambda v: f"{100 * (np.exp(v) - 1):.0f} %") if rel else (lambda v: f"{v:.0f}")
        row = {"plain": [], "with_products": []}
        for tag in TAGS:
            roles = json.loads(Path(f"{T}_roles{'' if tag == 'full' else '_' + tag}.json").read_text())["roles"]
            tr = np.array([roles.get(f"energyfb_stage1_2026-11-10/{int(i)}") == "train" for i in idx]) & ok
            for key, A in (("plain", X), ("with_products", X2)):
                m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=0).fit(A[tr], y[tr])
                row[key].append(float(np.sqrt(np.mean((m.predict(A[te]) - y[te]) ** 2))))
        base = float(np.sqrt(np.mean((np.median(y[tr]) - y[te]) ** 2)))
        res[name] = {**row, "median_predictor": base}
        L.append(f"  {name:32s} trees {' / '.join(fmt(v) for v in row['plain'])} | with products {' / '.join(fmt(v) for v in row['with_products'])} | predicting the median: {fmt(base)}")
    (OUT / "transverse_standin.txt").write_text("\n".join(L) + "\n"); (OUT / "transverse_standin.json").write_text(json.dumps(res, indent=1)); print("\n".join(L))


if __name__ == "__main__":
    main()
