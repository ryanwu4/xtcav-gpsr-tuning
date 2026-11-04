"""Stage F Phase 0.5b: drive-witness energy-lobe offset on the DTOTR2 energy (y) axis, real vs S2E.

The XTCAV separation slope vs L2 is roughly R56(BC14) x d(dE_DW)/d(phi_L2), and d(dE_DW)/d(phi_L2) is roughly
the L2 chirp acting on the post-BC11 separation s1. The energy-lobe offset on DTOTR2 (vertical dispersion ~59 mm
after B5D36) measures dE_DW directly, so comparing its model / measured slope with the separation slope ratio
separates "s1 x L2 chirp too large" (both ratios > 1 alike) from "BC14 R56 too large" (energy ratio ~1,
separation ratio > 1). Both sides use the energy-gate split of twobunch_s2e_rl.xtcav_metrics (split at the
y-projection minimum between the two most prominent peaks); the band with more intensity is called the drive.

lobe_stats(img, y_mm): per-band intensity-weighted y centroid [mm], y-peak positions, intensity fractions.

Real side (this script): every classified on-shot of the E331 runs, processed frame without row correction
(refs {}), as stageE_real_features.py.

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageF_energy_lobes.py E331_16021 ...
-> results/stageF/energy_lobes/<run>_real.npz
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageF" / "energy_lobes"


def lobe_stats(img, y_mm, smooth_sigma_px=2.0):
    img = np.asarray(img, float)
    yproj = ndimage.gaussian_filter(img.sum(axis=1), sigma=smooth_sigma_px)
    pks, _ = signal.find_peaks(yproj)
    if len(pks) < 2 or img.sum() <= 0:
        return {"ok": False}
    prom = signal.peak_prominences(yproj, pks)[0]
    top2 = np.sort(pks[np.argsort(prom)[::-1][:2]])
    between = np.arange(top2[0], top2[1] + 1)
    split = int(between[np.argmin(yproj[between])])
    rows = img.sum(axis=1)
    y = np.asarray(y_mm, float)
    lo, hi = rows[:split], rows[split:]
    if lo.sum() <= 0 or hi.sum() <= 0:
        return {"ok": False}
    out = {"ok": True, "y_lo_mm": float(np.average(y[:split], weights=lo)),
           "y_hi_mm": float(np.average(y[split:], weights=hi)),
           "ypk_lo_mm": float(y[top2[0]]), "ypk_hi_mm": float(y[top2[1]]),
           "f_lo": float(lo.sum() / rows.sum())}
    drive_hi = out["f_lo"] < 0.5
    out["dy_DW_mm"] = (out["y_hi_mm"] - out["y_lo_mm"]) * (1.0 if drive_hi else -1.0)   # drive - witness
    out["dy_abs_mm"] = abs(out["y_hi_mm"] - out["y_lo_mm"])
    out["dypk_abs_mm"] = abs(out["ypk_hi_mm"] - out["ypk_lo_mm"])
    return out


def main():
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "scripts"))
    from xtcav_gpsr_tuning import targets_real as T  # noqa: PLC0415
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ("step", "scan_val", "streak_sign", "ok", "y_lo_mm", "y_hi_mm", "ypk_lo_mm", "ypk_hi_mm", "f_lo",
            "dy_DW_mm", "dy_abs_mm", "dypk_abs_mm", "counts")
    for name in sys.argv[1:]:
        ds, cls, steps, a, _ = T.load_dataset(name)
        scan_vals = np.asarray(ds.params["scanVals"], float)
        on = sorted([(int(i), 1.0) for i in cls["ix_plus"]] + [(int(i), -1.0) for i in cls["ix_neg"]])
        F = {k: np.full(len(on), np.nan) for k in keys}
        for k, (i, sgn) in enumerate(on):
            st = int(steps[i])
            F["step"][k], F["streak_sign"][k] = st, sgn
            F["scan_val"][k] = scan_vals[st - 1] if 1 <= st <= len(scan_vals) else np.nan
            f = T.processed_frame(a, i, {}, st)
            F["counts"][k] = f.sum()
            if f.sum() <= 0:
                continue
            r = lobe_stats(f, np.arange(f.shape[0]) * T.PIXEL_UM * 1e-3)
            F["ok"][k] = float(r["ok"])
            if r["ok"]:
                for kk in keys[4:-1]:
                    F[kk][k] = r[kk]
        dead = F["counts"] < 0.2 * np.nanmedian(F["counts"][F["counts"] > 0])
        F["ok"][dead] = 0.0
        np.savez_compressed(OUT / f"{name}_real.npz", **F)
        m = F["ok"] > 0
        med = [np.nanmedian(F["dy_abs_mm"][m & (F["step"] == s)]) for s in range(1, len(scan_vals) + 1)]
        print(f"{name}: {m.sum()}/{len(on)} two-lobe shots; per-step median |dy| {np.nanmin(med):.3f}..{np.nanmax(med):.3f} mm",
              flush=True)


if __name__ == "__main__":
    main()
