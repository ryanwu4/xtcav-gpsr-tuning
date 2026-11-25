"""The surrogate's bend of x over the energy rows at a fit's state against the measured one, without a Bmad probe:
stageG_gap_off.py's measures for the fit's own beam at every fitted row that has a measured TCAV-off image (variant
'none'), TCAV off, no row correction. Also the image distance of the two uncorrected TCAV-off images. Nothing is fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_off_fit.py results/stageE/fits/FIT.json [EVERY]
-> results/stageG/gap/off_fit_<FIT>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402
from stageG_gap_off import E331_MATCHED, MATCH_TOL_DEG, NONE, curve, curve_diff, measured_off  # noqa: E402

MOVERS = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset", "S1ER_xOffset", "S1ER_yOffset"]


@torch.no_grad()
def main():
    path = Path(sys.argv[1])
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    m, t, pos, _ = S.build(REPO / path, "fitted", "cuda")
    fit = json.loads((REPO / path).read_text())
    best = min(fit["fits"], key=lambda q: q["final_img_loss"])
    pivot = {k.split("/")[1]: v.get("pivot_scan_deg", 0.0) for k, v in best["per_run"].items()}
    rows_meta = best.get("meta", [])
    rows_meta = [x for part in rows_meta for x in part] if rows_meta and isinstance(rows_meta[0], list) else rows_meta
    scan = {(mt["run"], int(mt["step"])): float(mt["scan_deg"]) for mt in rows_meta}
    e331 = m.session == "E331"
    meas = {r: measured_off(r) for r in (("16035",) if e331 else ("15668", "15671", "15673")) if (REPO / NONE[r]).exists()}
    keys = list(m.s.norm["knob_keys"])
    lo, hi = (np.array(m.s.norm[k], float) for k in ("knob_low", "knob_high"))
    out = []
    rc0 = m.row_center
    m.row_center = False
    try:
        for (run, step), i in sorted(pos.items())[::every]:
            im = None
            if not e331 and run in meas and int(step) in meas[run][0]:
                im = meas[run][0][int(step)]
            elif e331 and run in E331_MATCHED + ("16035",) and "16035" in meas and (run, int(step)) in scan:
                im35, sc35 = meas["16035"]
                dist = scan[(run, int(step))] - pivot[run]
                s = min(im35, key=lambda q: abs((sc35[q] - pivot["16035"]) - dist))
                if abs((sc35[s] - pivot["16035"]) - dist) <= MATCH_TOL_DEG:
                    im = im35[s]
            if im is None:
                continue
            off = m.forward_full(rows=[i])[2][0].double().cpu().numpy()
            dm, wm, sm = curve(im)
            ds, ws, ss = curve(off)
            a, b = np.clip(im, 0, None), np.clip(off, 0, None)
            out.append({"run": run, "step": int(step), **{f"meas_{k}": v for k, v in sm.items()}, **{f"surr_{k}": v for k, v in ss.items()},
                        "diff": curve_diff(dm, wm, ds, ws), "tv_off": float(np.abs(a / a.sum() - b / b.sum()).sum())})
    finally:
        m.row_center = rc0
    (REPO / "results/stageG/gap").mkdir(parents=True, exist_ok=True)
    (REPO / "results/stageG/gap" / f"off_fit_{path.stem}.json").write_text(json.dumps(out))
    med = lambda k, R: float(np.nanmedian([o[k] for o in R]))
    print(f"== {path.stem}: {len(out)} rows with a measured TCAV-off image; row correction in this fit: {fit.get('row_correction', True)}")
    print("   movers [um]: " + "  ".join(f"{k.replace('_xOffset', ' x').replace('_yOffset', ' y')} {1e6 * (lo[keys.index(k)] + float(m.knobs()[0, keys.index(k)]) * (hi[keys.index(k)] - lo[keys.index(k)])):+.0f}" for k in MOVERS))
    for grp, R in [("all", out)] + [(run, [o for o in out if o["run"] == run]) for run in sorted(set(o["run"] for o in out))]:
        print(f"   {grp:5s} n {len(R):3d}: bend rms measured {med('meas_bend_rms', R):6.1f} | surrogate {med('surr_bend_rms', R):6.1f}; shear {med('meas_shear', R):+7.1f} | {med('surr_shear', R):+7.1f}; "
              f"x rms rows centred {med('meas_xrms_centred', R):6.1f} | {med('surr_xrms_centred', R):6.1f}; curves differ by {med('diff', R):6.1f} um; uncorrected TCAV-off image distance {med('tv_off', R):.3f}")


if __name__ == "__main__":
    main()
