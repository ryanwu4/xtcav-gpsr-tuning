"""Measured TCAV-off tilt and bend of x over energy at every scan step of one run; no model, no fit.

The numbers are those of scripts/stageG_gap_off.py for its 'measured' image (same image, same routine: the step's
TCAV-off average in the model's orientation, x centre per energy row from the deployed row fits), but for every step
that has TCAV-off shots instead of only the rows of a probe or a fit. Runs with a targets file of variant 'none':
15668, 15671, 15673 (E300), 16035 (E331; the only E331 run with TCAV-off shots).

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff python scripts/stageG_gap_off_measured.py 16035
-> results/stageG/gap/off_measured_<run>.json: per step scan_deg, shear ("tilt": straight-line change of the x centre
   across the beam's energy extent, screen um), bend_rms, xrms_raw, xrms_centred, n_off (shots averaged)
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def main():
    import stageG_gap_off as G

    run = sys.argv[1]
    ims, scan = G.measured_off(run)
    n_off = np.load(REPO / G.NONE[run])["n_off"]
    rows = []
    for i in sorted(ims):
        _, _, st = G.curve(ims[i])
        rows.append({"run": run, "step": int(i), "scan_deg": scan[i], "n_off": int(n_off[i]), **st})
    out = G.OUT / f"off_measured_{run}.json"
    out.write_text(json.dumps({"run": run, "rows": rows}, indent=1))
    for r in rows[:: max(1, len(rows) // 20)]:
        print(f"step {r['step']:2d} scan {r['scan_deg']:+6.2f} deg: tilt {r['shear']:+7.0f} um, bend rms {r['bend_rms']:5.0f} um, n {r['n_off']}")
    print(f"-> {out.relative_to(REPO)} ({len(rows)} steps)")


if __name__ == "__main__":
    main()
