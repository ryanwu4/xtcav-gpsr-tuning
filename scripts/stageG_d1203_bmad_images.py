"""Measured, surrogate and Bmad DTOTR2 images at every row of a D1203 Bmad probe (both streak signs and TCAV off), for
the notebook figures (12-04). Bmad's XTCAVF beam goes through the same render as in stageF_score_bmad_probe.py.

  (fit env) python scripts/stageG_d1203_bmad_images.py PROBE POINT
-> results/stageG/d1203/figdata/bmad_PROBE_POINT.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageF_score_bmad_probe import bmad_beam, build, render  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("point")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"][a.point]
    m, t, pos, _ = build(pt["fit"], pt["state"], "cuda")
    out = {k: [] for k in ("meas", "meas_off", "cnf", "cnf_off", "bmad", "bmad_off", "run", "step")}
    for r in (q for q in probe["rows"] if q["point"] == a.point):
        h5, js = pdir / f"sample_{r['idx']:05d}_XTCAVF.h5", pdir / f"sample_{r['idx']:05d}.json"
        if not (js.exists() and json.loads(js.read_text()).get("success", False) and h5.exists()):
            continue
        i = pos[(r["run"], r["step"])]
        ci, _, co = m.forward_full(rows=[i])
        beam, qd, qw, _ = bmad_beam(m, h5)
        bi, bo, _ = render(m, beam, qd, qw, i)
        for k, v in (("meas", t["images"][:, i]), ("meas_off", t["off"][i]), ("cnf", ci[:, 0]), ("cnf_off", co[0]),
                     ("bmad", bi[:, 0]), ("bmad_off", bo[0])):
            out[k].append(v.float().cpu().numpy())
        out["run"].append(r["run"]), out["step"].append(r["step"])
    p = REPO / "results/stageG/d1203/figdata" / f"bmad_{a.probe}_{a.point}.npz"
    np.savez_compressed(p, **{k: np.array(v) for k, v in out.items()})
    tv = np.abs(np.array(out["bmad"]) - np.array(out["meas"])).sum((-2, -1)).mean(1)
    print(f"{a.probe} {a.point}: {len(tv)} rows, Bmad TV median {np.median(tv):.3f} -> {p}")


if __name__ == "__main__":
    main()
