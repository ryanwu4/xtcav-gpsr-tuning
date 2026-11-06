"""Stage G from-scratch MFFF model (Ryan 11-05): give a merged MFFF table its own particle scaler. The merged table's
norm carries the warm-start checkpoint's scaler (XTCAVF statistics, so a warm-started model and the table agree); a
model trained from scratch should standardize with the MFFF statistics. Same definition as twobunch_s2e_rl
preprocess._scaler(mode="intrabunch"): over the density-trainable bunches, the pooled raw mean and the pooled
per-sample-centred std, accumulated in float64 over row chunks. Writes <out>.h5 / <out>_truth.h5 as symlinks to the
merged table and <out>_norm.json with the new scaler.

  python scripts/stageG_scratch_norm.py --table processed/<merged>.h5 --out processed/<merged>s
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np


def scaler(f, parts, mask, chunk=512):
    m = f[mask][...]
    n, s1 = 0, np.zeros(6)
    for i0 in range(0, len(m), chunk):
        sel = np.flatnonzero(m[i0:i0 + chunk]) + i0
        if len(sel):
            x = f[parts][sel].astype(np.float64)
            n += x.shape[0] * x.shape[1]
            s1 += x.sum(axis=(0, 1))
    mean = s1 / n
    s2 = np.zeros(6)
    for i0 in range(0, len(m), chunk):
        sel = np.flatnonzero(m[i0:i0 + chunk]) + i0
        if len(sel):
            x = f[parts][sel].astype(np.float64)
            s2 += ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=(0, 1))
    return mean, np.maximum(np.sqrt(s2 / n), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True, help="output stem (no extension)")
    a = ap.parse_args()
    t, out = Path(a.table), Path(a.out)
    norm = json.loads(t.with_name(t.stem + "_norm.json").read_text())
    with h5py.File(t, "r") as f:
        dm, ds = scaler(f, "drive_parts", "drive_density")
        wm, ws = scaler(f, "witness_parts", "witness_density")
    old = {k: norm[k] for k in ("drive_std", "witness_std")}
    norm.update(drive_mean=dm.tolist(), drive_std=ds.tolist(), witness_mean=wm.tolist(), witness_std=ws.tolist(),
                scaler_note="intrabunch scaler recomputed on this MFFF table (stageG_scratch_norm.py)")
    for src, dst in ((t, out.with_suffix(".h5")), (t.with_name(t.stem + "_truth.h5"), out.with_name(out.name + "_truth.h5"))):
        if not dst.exists():
            os.symlink(src.resolve(), dst)
    out.with_name(out.name + "_norm.json").write_text(json.dumps(norm, indent=2))
    print(f"-> {out}.h5 (+ _truth.h5 symlinks, _norm.json)")
    print("  drive std   XTCAVF-scaler", np.round(old["drive_std"], 9).tolist(), "\n              MFFF        ", np.round(ds, 9).tolist())
    print("  witness std XTCAVF-scaler", np.round(old["witness_std"], 9).tolist(), "\n              MFFF        ", np.round(ws, 9).tolist())


if __name__ == "__main__":
    main()
