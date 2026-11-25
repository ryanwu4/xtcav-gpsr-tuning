"""Where the fitted E331 and E300 states sit in the surrogate's training rows: per input the percentile of the state's
value among the training rows and the share of training rows within 5 % of the input's range of it. Read-only.

  python scripts/stageG_gap_train_density.py PROBE [PROBE ...]
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/energyfb_stage1_2abc_mfff_P4096_2026-11-14")
REPO = Path(__file__).resolve().parents[1]


def main():
    norm = json.loads(Path(str(TB) + "_norm.json").read_text())
    keys, lo, hi = list(norm["knob_keys"]), np.array(norm["knob_low"]), np.array(norm["knob_high"])
    with h5py.File(str(TB) + ".h5", "r") as f:
        K, hold = f["knobs"][:], f["holdout"][:]
    K = K[~hold]
    raw = (K.min(0) < -0.01).any() or (K.max(0) > 1.01).any()
    U = (K - lo) / (hi - lo) if raw else K                    # training rows in units of each input's range
    print(f"training rows {len(U)} (held-out removed); table knobs stored {'physical' if raw else 'normalised'}")
    states = {}
    for name in sys.argv[1:]:
        R = [r for r in json.loads((REPO / "data" / name / "score.json").read_text())["rows"] if r.get("tv_cnf_bmad_fit") is not None]
        X = np.array([[json.loads((REPO / "data" / name / f"sample_{r['linac_id']:05d}.json").read_text())["knobs"][k] for k in keys] for r in R])
        states[name] = ((X - lo) / (hi - lo), np.array([r["tv_cnf_bmad_fit"] for r in R]))
    names = list(states)
    print(f"{'input':34s} | training 5 % / 50 % / 95 % (range units) | " + " | ".join(f"{n[-22:]:>22s}: value, pct, share within 0.05" for n in names))
    for j, k in enumerate(keys):
        u = U[:, j]
        cells = []
        for n in names:
            x = np.median(states[n][0][:, j])
            cells.append(f"{x:22.3f}, {100 * (u < x).mean():5.1f}, {(np.abs(u - x) < 0.05).mean():.3f}")
        short = k.replace("distgen:", "").replace(":value", "")[-34:]
        print(f"{short:34s} | {np.quantile(u, .05):5.2f} / {np.quantile(u, .5):5.2f} / {np.quantile(u, .95):5.2f}            | " + " | ".join(cells))
    # joint: nearest training rows in the whole input space and in blocks of inputs
    blocks = {"all 35": list(range(len(keys))),
              "sextupoles (6)": [j for j, k in enumerate(keys) if k.startswith("S") and k.endswith("kG")],
              "movers (8)": [j for j, k in enumerate(keys) if "Offset" in k and k.startswith("S")],
              "injector (13)": [j for j, k in enumerate(keys) if "distgen" in k or "GUNF" in k or "SOL" in k or "L0" in k or k in ("laser_timing_ps", "drive_fraction")],
              "L1, L2": [keys.index("L1PhaseSet"), keys.index("L2PhaseSet")]}
    for lab, idx in blocks.items():
        out = []
        for n in names:
            X = states[n][0][:, idx]
            d = np.sqrt(((X[:, None, :] - U[None, :, idx]) ** 2).mean(-1))          # rms distance per input, range units
            d.sort(1)
            out.append(f"{n[-22:]}: nearest {np.median(d[:, 0]):.3f}, 10th {np.median(d[:, 9]):.3f}, 100th {np.median(d[:, 99]):.3f}, rows within 0.10: {np.median((d < 0.10).sum(1)):.0f}, within 0.15: {np.median((d < 0.15).sum(1)):.0f}")
        print(f"{lab:16s} rms distance per input to training rows (median over the probe's rows) | " + " | ".join(out))


if __name__ == "__main__":
    main()
