"""What the comparison of a fitted state looks like with NO row correction on any side (measured, surrogate, Bmad),
beside the comparison as the fit makes it (each side's rows centred on its own TCAV-off image). Nothing is refitted:
the fitted state is only re-rendered. Measured images without the correction: targets variant 'none'
(scripts/build_targets_variants.py --variant none). Per row of the probe, streaked images (both signs where measured)
and the TCAV-off image: surrogate against measured, Bmad against measured, surrogate against Bmad.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_norowcorr.py PROBE [EVERY]
-> results/stageG/gap/norowcorr_<probe>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_stageE_fit as F  # noqa: E402
import stageF_score_bmad_probe as S  # noqa: E402
from xtcav_gpsr_tuning.stage_d import load_targets  # noqa: E402

NONE = {"15668": "results/stageD3/15668/targets_rowref_none_streak0.6.npz", "15671": "results/stageD3/15671/targets_rowref_none_streak0.6.npz",
        "15673": "results/stageD2/15673/targets_rowref_none_streak0.6.npz", "16035": "results/stageE/16035/targets_rowref_none_streak0.6.npz",
        "16021": "results/stageE/16021/targets_rowref_none_streak0.6.npz", "16022": "results/stageE/16022/targets_rowref_none_streak0.6.npz"}
tv = lambda a, b: float((a - b).abs().sum())


@torch.no_grad()
def main():
    name = sys.argv[1]
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    dev = m.base.device
    meas = {}
    for run, path in NONE.items():
        if (REPO / path).exists():
            raw = load_targets({"targets_npz": path}, device=dev)
            o = F.orient_targets(raw, *F.HYP[m.session])
            meas[run] = (o["images"], o["off"], {k: k for k in range(o["off"].shape[0])})   # step = position, from 0, as the fit counts
    rows = [r for r in probe["rows"] if r["point"] == "fit" and r["run"] in meas][::every]
    out = []
    for r in rows:
        i = pos[(r["run"], r["step"])]
        img_n, off_n, where = meas[r["run"]]
        if int(r["step"]) not in where:
            continue
        k = where[int(r["step"])]
        slots = [s for s in (0, 1) if float(t["images"][s, i].sum()) > 0 and float(img_n[s, k].sum()) > 0]
        if not slots:
            continue
        beam, qd, qw, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
        rec = {"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"])}
        rc0 = m.row_center
        for lab, rc in (("corrected", rc0), ("none", False)):
            m.row_center = rc
            try:
                ci, _, co = m.forward_full(rows=[i])
                bi, bo, _ = S.render(m, beam, qd, qw, i)
            finally:
                m.row_center = rc0
            real = [(t["images"][s, i] if lab == "corrected" else img_n[s, k]) for s in slots]
            roff = t["off"][i] if lab == "corrected" else off_n[k]
            mean = lambda v: float(np.mean(v))
            rec[f"{lab}_surr_meas"] = mean([tv(ci[s, 0], x) for s, x in zip(slots, real)])
            rec[f"{lab}_bmad_meas"] = mean([tv(bi[s, 0], x) for s, x in zip(slots, real)])
            rec[f"{lab}_surr_bmad"] = mean([tv(ci[s, 0], bi[s, 0]) for s in slots])
            if float(roff.sum()) > 0:
                rec[f"{lab}_off_surr_meas"], rec[f"{lab}_off_bmad_meas"] = tv(co[0], roff), tv(bo[0], roff)
            rec[f"{lab}_off_surr_bmad"] = tv(co[0], bo[0])
        out.append(rec)
    (REPO / "results/stageG/gap").mkdir(parents=True, exist_ok=True)
    (REPO / "results/stageG/gap" / f"norowcorr_{name}.json").write_text(json.dumps(out))
    med = lambda key, R: float(np.median([o[key] for o in R if key in o])) if any(key in o for o in R) else float("nan")
    print(f"== {name}: {len(out)} rows with measured images without the row correction (runs {sorted(set(o['run'] for o in out))})")
    for grp, R in [("all", out)] + [(run, [o for o in out if o["run"] == run]) for run in sorted(set(o["run"] for o in out))]:
        for lab, what in (("corrected", "rows centred on each side's own TCAV-off image (as fitted)"), ("none", "no row correction on any side")):
            print(f"   {grp:5s} {what:62s} streaked: surrogate-measured {med(lab + '_surr_meas', R):.3f} | Bmad-measured {med(lab + '_bmad_meas', R):.3f} | surrogate-Bmad {med(lab + '_surr_bmad', R):.3f}"
                  f" || TCAV off: {med(lab + '_off_surr_meas', R):.3f} | {med(lab + '_off_bmad_meas', R):.3f} | {med(lab + '_off_surr_bmad', R):.3f}")


if __name__ == "__main__":
    main()
