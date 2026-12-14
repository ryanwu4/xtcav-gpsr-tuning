"""DTOTR2 energy axis of the 12-03 beam from DAQ E331_20445 ("spectrometer dipole calibration": B5D36 BDES 8 .. 13
GeV/c in 0.5 steps, 40 shots each), against the fit model's (session D1203 optics, TDC off).

The beam's momentum p stays fixed while the dipole's setting p0 moves, so the bend angle scales as p0 / p and a bend
followed by a drift puts the centroid at y = eta * (1 - p0 / p) + c: linear in p0, eta = -p * dy/dp0 (eta = the screen's
dispersion at the reference momentum; p = 10 GeV, the BC20 energy feedback's setpoint; per-shot energy jitter from
BPM 2445 averages out). The form y = eta * (p / p0 - 1) + c (linear in 1 / p0) is only its first order in p / p0 - 1 and
is reported as a check (12-04: an earlier version took it as the primary fit). Per shot: background-subtracted oriented frame (rows = energy axis,
as the fit's targets; RESOLUTION 31.22 um), pixels below 35 counts zeroed, row centroid; frames with < 0.2 x the
median counts or the centroid within 30 px of the sensor edge dropped. Fit over the step medians. Model eta: the D1203
segment's R36 (XTCAVF -> DTOTR2, numerical R-matrix at the reference energy), on the same rows axis.

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=... python scripts/stageG_d1203_energy_cal.py
-> results/stageG/d1203/energy_cal.json, energy_cal.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "d1203"
P_BEAM = 10.0          # GeV/c


def measure():
    from xtcav_gpsr_tuning import targets_real as T
    _, DATASET = T._import_deployed()
    ds = DATASET(str(T.XTCAV_ROOT), "E331", "20445")
    vals = np.asarray(ds.params["scanVals"], float)
    steps = np.asarray(ds.common_stepIndex, int)
    bg = ds.getImageBackground("DTOTR2").astype(float)
    rows, counts, cal = [], [], None
    for i in range(len(steps)):
        im = ds.getImage("DTOTR2", i)
        d = np.asarray(im.data, float) - bg
        d = np.where(d < T.NOISE_THRESHOLD, 0.0, d)
        cal = float(im.cal)                                 # mm / px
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
    return per, cal, H, d.shape


def model_eta_mm():
    import torch
    import run_stageE_fit as F
    from xtcav_gpsr_tuning.segment import set_quads_kG  # noqa: F401  (import path set by run_stageE_fit)
    from xtcav_segment.segment import numerical_rmatrix
    cfg, setup, _ = F.get_setup(F.MODEL if F.MODEL != F.D3.MODEL else "cnf_h_long_nolatent_boxcentre", "cpu")
    seg = F.session_setup(setup, "D1203").segment
    for e in seg.elements:
        if type(e).__name__ in ("TransverseDeflectingCavity",):
            e.voltage = torch.zeros_like(torch.as_tensor(e.voltage))
    R = numerical_rmatrix(seg, float(setup.spec["meta"]["ref_energy_eV"]))
    return float(R[2, 5]) * 1e3, float(R[0, 5]) * 1e3


def main():
    per, cal, H, shape = measure()
    good = [q for q in per if q["row_median"] is not None and q["n"] >= 10]
    p0 = np.array([q["bdes_GeV"] for q in good])
    y = np.array([q["row_median"] for q in good]) * cal                  # mm, rows axis
    # y = eta (1 - p0 / p) + c: linear in p0, d y / d p0 = -eta / p
    c1, cov1 = np.polyfit(p0, y, 1, cov=True)
    res1 = y - np.polyval(c1, p0)
    eta_lin, eta_lin_err = -P_BEAM * c1[0], P_BEAM * float(np.sqrt(cov1[0, 0]))
    # check: its first order in p / p0 - 1, y = eta (p / p0 - 1) + c (linear in 1 / p0)
    A = np.stack([P_BEAM / p0 - 1.0, np.ones_like(p0)], 1)
    (eta_inv, c0), *_ = np.linalg.lstsq(A, y, rcond=None)
    res_inv = y - A @ np.array([eta_inv, c0])
    try:
        eta_model, etax_model = model_eta_mm()
    except Exception as exc:                      # report the measurement even if the model part fails
        eta_model, etax_model = None, None
        print("model eta failed:", repr(exc))
    out = {"steps": per, "pixel_mm": cal, "frame_shape": list(shape), "p_beam_GeV": P_BEAM,
           "eta_mm_linear_fit": float(eta_lin), "eta_mm_linear_fit_err": eta_lin_err,
           "eta_mm_inverse_fit_check": float(eta_inv),
           "rms_residual_mm": {"inverse": float(np.sqrt(np.mean(res_inv ** 2))), "linear": float(np.sqrt(np.mean(res1 ** 2)))},
           "steps_used": [float(v) for v in p0], "eta_model_R36_mm": eta_model, "eta_x_model_R16_mm": etax_model}
    if eta_model:
        out["nu_y_measured_over_model"] = abs(float(eta_lin)) / abs(eta_model)
        out["nu_y_err"] = eta_lin_err / abs(eta_model)
    (OUT / "energy_cal.json").write_text(json.dumps(out, indent=1))
    for q in per:
        print(f"  BDES {q['bdes_GeV']:5.1f}: {q['n']:2d}/{q['n_all']:2d} shots, row {q['row_median']}", flush=True)
    print(f"eta (linear in p0) {eta_lin:+.2f} +- {eta_lin_err:.2f} mm, rms residual {out['rms_residual_mm']['linear']:.3f} mm; "
          f"check, linear in 1/p0: {eta_inv:+.2f} mm (rms {out['rms_residual_mm']['inverse']:.3f}); model R36 {eta_model} mm, "
          f"R16 {etax_model} mm; measured / model {out.get('nu_y_measured_over_model')}", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ax[0].plot(p0, y, "ko")
    pp = np.linspace(p0.min(), p0.max(), 100)
    ax[0].plot(pp, np.polyval(c1, pp), "C3-", label=f"linear in p0: eta {eta_lin:+.1f} mm")
    ax[0].plot(pp, eta_inv * (P_BEAM / pp - 1) + c0, "C0--", label=f"check, linear in 1/p0: {eta_inv:+.1f} mm")
    ax[0].set_xlabel("B5D36 BDES (GeV/c)"), ax[0].set_ylabel("beam centroid, energy axis (mm)"), ax[0].legend()
    ax[1].plot(p0, res1 * 1e3, "C3o-", label="linear in p0"), ax[1].plot(p0, res_inv * 1e3, "C0s--", label="linear in 1/p0")
    ax[1].set_xlabel("B5D36 BDES (GeV/c)"), ax[1].set_ylabel("residual (um)"), ax[1].legend()
    fig.savefig(OUT / "energy_cal.png", dpi=100)
    print(OUT / "energy_cal.json")


if __name__ == "__main__":
    main()
