"""DTOTR2 energy axis from any B5D36 dipole-calibration DAQ, with the same method as stageG_d1203_energy_cal.py (which
stays as run for 12-03's E331_20445): per-shot row centroid, step medians, y = eta (1 - p0 / p) + c, eta = -p dy/dp0.
Model eta: the session segment's R36 with and without the 0.6 m DTOTR2_CORR drift (Ryan 12-06: no drift).
12-04: E331_20452 (10:39, B5D36 8 -> 13 GeV/c, XTCAV off).
  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=... python scripts/stageG_energy_cal_run.py RUN SESSION OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
P_BEAM = 10.0          # GeV/c


def measure(run):
    from xtcav_gpsr_tuning import targets_real as T
    _, DATASET = T._import_deployed()
    ds = DATASET(str(T.XTCAV_ROOT), "E331", run)
    vals = np.asarray(ds.params["scanVals"], float)
    steps = np.asarray(ds.common_stepIndex, int)
    bg = ds.getImageBackground("DTOTR2").astype(float)
    rows, counts, cal = [], [], None
    for i in range(len(steps)):
        im = ds.getImage("DTOTR2", i)
        d = np.asarray(im.data, float) - bg
        d = np.where(d < T.NOISE_THRESHOLD, 0.0, d)
        cal = float(im.cal)
        p = d.sum(1)
        counts.append(p.sum())
        rows.append((p * np.arange(len(p))).sum() / p.sum() if p.sum() > 0 else np.nan)
    rows, counts = np.array(rows), np.array(counts)
    H = d.shape[0]
    ok = (counts > 0.2 * np.median(counts)) & (rows > 30) & (rows < H - 30)
    per = []
    for k, v in enumerate(vals, start=1):
        s = ok & (steps == k)
        per.append({"bdes_GeV": float(v), "n": int(s.sum()), "n_all": int((steps == k).sum()),
                    "row_median": float(np.median(rows[s])) if s.any() else None,
                    "row_std": float(np.std(rows[s])) if s.sum() > 1 else None})
    return per, cal, list(d.shape)


def model_eta_mm(session):
    import torch
    import run_stageE_fit as F
    from xtcav_gpsr_tuning.segment import element_by_name
    from xtcav_segment.segment import numerical_rmatrix
    cfg, setup, _ = F.get_setup(F.MODEL if F.MODEL != F.D3.MODEL else "cnf_h_long_nolatent_boxcentre", "cpu")
    out = {}
    for drift in (True, False):
        seg = F.session_setup(setup, session).segment
        if not drift:
            dr = element_by_name(seg, "DTOTR2_CORR")
            dr.length = dr.length * 0.0
        for e in seg.elements:
            if type(e).__name__ == "TransverseDeflectingCavity":
                e.voltage = torch.zeros_like(torch.as_tensor(e.voltage))
        R = numerical_rmatrix(seg, float(setup.spec["meta"]["ref_energy_eV"]))
        out["with_drift" if drift else "no_drift"] = float(R[2, 5]) * 1e3
    return out


def main():
    run, session, outp = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    per, cal, shape = measure(run)
    good = [q for q in per if q["row_median"] is not None and q["n"] >= 10]
    p0 = np.array([q["bdes_GeV"] for q in good])
    y = np.array([q["row_median"] for q in good]) * cal
    c1, cov1 = np.polyfit(p0, y, 1, cov=True)
    res1 = y - np.polyval(c1, p0)
    eta, eta_err = -P_BEAM * c1[0], P_BEAM * float(np.sqrt(cov1[0, 0]))
    model = model_eta_mm(session)
    out = {"run": run, "session": session, "steps": per, "pixel_mm": cal, "frame_shape": shape,
           "eta_mm": float(eta), "eta_mm_err": eta_err, "rms_residual_mm": float(np.sqrt(np.mean(res1 ** 2))),
           "model_R36_mm": model,
           "nu_y": {k: abs(float(eta)) / abs(v) for k, v in model.items()},
           "nu_y_err": {k: eta_err / abs(v) for k, v in model.items()}}
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1))
    for q in per:
        print(f"  BDES {q['bdes_GeV']:5.2f}: {q['n']:2d}/{q['n_all']:2d} shots, row {q['row_median']}", flush=True)
    print(f"{run}: eta {eta:+.2f} +- {eta_err:.2f} mm (rms residual {out['rms_residual_mm']:.3f} mm, {len(good)} steps); "
          f"model R36 {model}; nu_y {out['nu_y']}", flush=True)


if __name__ == "__main__":
    main()
