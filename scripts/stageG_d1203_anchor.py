"""L2 anchor of the 12-03 fit (Ryan 12-04: separation anchor +-3 deg): at the prior state, the model's energy-gated
drive-witness separation over the fitted steps against the measured one, as a function of the L2 reference
(model L2 at PDES -45). Measured = the deploy reading (spacing_um, 1000 um/deg for both signs) x 1000 / mean of the
two signs' calibrations (936.4, 1024): the reading's screen distance over the true streak. Model = the mean over both
streak signs of fit.energy_gated_separation, converted with the mean calibration (the per-sign voltage ratios average
out). Prints, per L2 reference, the median and spread of model / measured, and the crossings of median = 1.

  (fit env, as run_stageE_fit.py) python scripts/stageG_d1203_anchor.py FIT_ARGS... -- --grid -54 -30 1
-> results/stageG/d1203/anchor_scan.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    argv = sys.argv[1:]
    k = argv.index("--")
    fit_args, own = argv[:k], argv[k + 1:]
    g0, g1, gs = (float(x) for x in own[own.index("--grid") + 1:own.index("--grid") + 4])
    grid = np.arange(g0, g1 + 1e-9, gs)
    # set the fit module's globals as a fit with these arguments would, with the L2 reference at the grid's centre
    F_main_globals(fit_args, float(np.median(grid)))
    cfg, cfg_d2, models, tgts, metas, runs_of = F.make_models(["D1203"], "A", "win", "cuda", seed=0)
    m = models[0]
    sel = json.loads((REPO / F.D1203_SEL).read_text())
    meas = np.array([s["spacing_um"] for b in sel if not b["heldout"] for s in b["steps"]], float)
    meas = meas * 1000.0 / (0.5 * (936.4 + 1024.0))
    assert len(meas) == m.base.shape[0], (len(meas), m.base.shape[0])
    cal = 0.5 * (F.D1203_CAL["+90"] + F.D1203_CAL["-90"])
    centre = float(np.median(grid))
    out = []
    for ref in grid:
        with torch.no_grad():
            m.l2_shift_deg.fill_(float(ref - centre))
            seps = []
            for lo in range(0, m.base.shape[0], F.CHUNK):
                rows = list(range(lo, min(lo + F.CHUNK, m.base.shape[0])))
                _, _, _, sep = m.forward_full(rows=rows, sep_cal_scaled=cal)
                seps.append(sep.mean(0).cpu().numpy())
            s = np.concatenate(seps)
        r = s / meas
        out.append({"l2_ref": float(ref), "median_ratio": float(np.median(r)), "p25": float(np.percentile(r, 25)),
                    "p75": float(np.percentile(r, 75)), "model_um": s.tolist()})
        print(f"L2 ref {ref:6.1f}: model/measured median {np.median(r):5.2f} (IQR {np.percentile(r, 25):.2f}-"
              f"{np.percentile(r, 75):.2f}); model median {np.median(s):6.1f} um, measured {np.median(meas):6.1f}", flush=True)
    med = np.array([o["median_ratio"] for o in out])
    x = []
    for i in range(len(grid) - 1):
        a, b = med[i] - 1.0, med[i + 1] - 1.0
        if a == 0 or a * b < 0:
            x.append(float(grid[i] + (grid[i + 1] - grid[i]) * a / (a - b)))
    print("crossings of median ratio = 1 at L2 ref:", [round(v, 2) for v in x], flush=True)
    p = REPO / "results/stageG/d1203/anchor_scan.json"
    p.write_text(json.dumps({"fit_args": fit_args, "measured_um": meas.tolist(), "scan": out, "crossings": x}, indent=1))
    print(p)


def F_main_globals(fit_args, l2_ref):
    """Apply run_stageE_fit's argument handling (its main() up to the fit loop) without fitting: parse the same
    arguments and set the module's globals the way main() does."""
    import argparse
    src = (Path(F.__file__)).read_text()
    start = src.index("def main():")
    end = src.index("    device = \"cuda\"", start)
    body = src[start:end].replace("def main():", "def _configure():", 1)
    ns = F.__dict__
    exec(compile(body, F.__file__, "exec"), ns)
    sys.argv = ["run_stageE_fit.py", *fit_args, "--d1203-l2-ref", str(l2_ref)]
    ns["_configure"]()


if __name__ == "__main__":
    main()
