"""Energy calibration of the DTOTR2 screen from the shot-to-shot energy jitter (docs/stageG_log.md 11-18 11:25, 16:30).

Inside one scan step the beam energy jitters by about 0.15 % rms at BC14. Three per-shot readings follow it:
  x801   BPMS:LI14:801 x    middle of BC14, design dispersion -437.4 mm, 4.5 GeV
  x2445  BPMS:LI20:2445 x   in BC20 after Q1ER (lattice monitor M11E, design dispersion +120.1 mm), 10 GeV
  y      DTOTR2 energy-axis centroid (daq2npz dtotr2_com_y_mm: median-3, threshold 35 counts, 16 px border masked)
Step means are removed, shots beyond 4 MAD dropped, errors from a bootstrap over shots.
  D_BC20 = eta_2445 * |cov(y, x801) / cov(x2445, x801)|
           reference BC20 (no RF between it and the screen); x801 is the instrument, so neither the noise of BPM 2445
           nor energy jitter added in L3 (seen by BPM 2445 and the screen alike) biases it
  D_BC14 = eta_801 / (E14/E20) * |cov(y, x801) / var(x801)|
           reference BC14, plain regression (BPM 801 moves 630 um rms, its noise is negligible); assumes the energy
           deviation is carried unchanged through L3
  carry  = |cov(x2445, x801) / var(x801)| * eta_801 / (E14/E20) / eta_2445
           energy deviation arriving at BC20 / the deviation carried unchanged from BC14;  D_BC14 = carry * D_BC20
With --ybpm, the same for the vertical BPMs of the final focus / spectrometer (vertical dispersion arriving at them,
reference BC20).
With --raw, y from the raw frames (stageG_screen_energy_profiles.py) without the 35-count cut: the light-weighted mean
energy, which is what the BPMs follow; and, as a check on the extraction, the same frames with the cut.
With --bands, each bunch's own energy band (the image summed over time, split at the valley between its two peaks):
the plain centroid weights the bands by their intensity above the 35-count cut, and that weight itself follows the
jitter (a bunch that gets shorter gets brighter), which moves the centroid without any energy change. Per band the
centroid is clean; D_bands = sum over bands of (mean weight x the band's own slope), reference BC20.

  python scripts/stageG_screen_dispersion_jitter.py            # the 14 E331 runs and the 2 E300 runs
-> results/stageG/anchor/screen_dispersion_jitter.{txt,json}
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NPZ = REPO.parent / "XTCAV_analysis" / "daq2npz" / "out"
ETA_801 = 437.36       # mm, |design| at BPM14801 (FACET2-S2E 361671f)
ETA_2445 = 120.10      # mm, design at M11E (the monitor between Q1ER and toroid 2452; the toroid itself has 99.4)
E_RATIO = 0.45         # 4.5 GeV at BC14 / 10 GeV at BC20
YBPMS = ["BPMS_LI20_3156_Y", "BPMS_LI20_3218_Y", "BPMS_LI20_3265_Y", "BPMS_LI20_3315_Y"]


def residuals(z, cols, good):
    """Within-step residuals of the named columns for the shots that pass `good` (steps with >= 8 such shots)."""
    names = [str(n) for n in z["states_scalar_feature_names"]]
    v = np.stack([z["states_scalar"][:, names.index(c)].astype(float) for c in cols], 1)
    tm = np.stack([z["states_scalar"][:, names.index(c)].astype(float) for c in ("BPMS_LI14_801_TMIT", "BPMS_LI20_2445_TMIT")], 1)
    ok = good & np.isfinite(v).all(1) & (tm > 0.8 * np.nanmedian(tm, 0)).all(1)
    step, scan = z["step"], z["scan_val"].astype(float)
    r, s = [], []
    for k in np.unique(step[ok]):
        m = ok & (step == k)
        if m.sum() >= 8:
            r.append(v[m] - np.median(v[m], 0))
            s.append(scan[m])
    r, s = np.concatenate(r), np.concatenate(s)
    mad = 1.4826 * np.median(np.abs(r - np.median(r, 0)), 0)
    keep = (np.abs(r) < 4 * mad).all(1)
    return r[keep], s[keep]


def band_readings(z):
    """Per shot: centroid [mm] of the low-y and the high-y energy band and the low-y band's share of the intensity
    (NaN where the summed profile does not show two peaks with a valley below 70 % of the smaller one)."""
    from scipy.ndimage import gaussian_filter1d
    n = len(z["step"])
    out = np.full((n, 3), np.nan)
    ye = z["states_projection_y_edges"][:, 0].astype(float)
    prof = np.nansum(z["states_projections_2d"][:, 0], axis=1, dtype=float)     # summed over time: (shots, energy bins)
    for i in np.nonzero(z["good_image"])[0]:
        p = prof[i]
        if not np.isfinite(p).all() or p.sum() <= 0:
            continue
        q = gaussian_filter1d(p, 2.0)
        pk = np.nonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]) & (q[1:-1] > 0.05 * q.max()))[0] + 1
        if len(pk) < 2:
            continue
        a = pk[np.argmax(q[pk])]
        far = pk[np.abs(pk - a) >= 10]
        if len(far) == 0:
            continue
        b = far[np.argmax(q[far])]
        lo, hi = min(a, b), max(a, b)
        v = lo + int(np.argmin(q[lo:hi + 1]))
        if q[v] > 0.7 * min(q[lo], q[hi]):
            continue
        yc = 0.5 * (ye[i, 1:] + ye[i, :-1])
        w = p[:v].sum() / p.sum()
        out[i] = (np.sum(p[:v] * yc[:v]) / p[:v].sum(), np.sum(p[v:] * yc[v:]) / p[v:].sum(), w)
    return out


# vertical plane from the last final-focus BPM to the screen (s [m], FACET2-S2E 361671f): BPM 3156 = M5FF, 3218 = M0EX,
# 3265 = M1EX, 3315 = M2EX; quads 1 m long; no quad between BPM 3315 and the screen
S_BPM = {"BPMS_LI20_3156_Y": 992.213, "BPMS_LI20_3218_Y": 998.672, "BPMS_LI20_3265_Y": 1000.896, "BPMS_LI20_3315_Y": 1003.120}
S_QUAD = {"Q0D": 997.385, "Q1D": 999.609, "Q2D": 1001.834}        # entrance
S_SCREEN, D_DIPOLE = 1016.163, 55.92                              # lattice DTOTR: 6 mrad x 9.32 m
BRHO_KGM = 333.564                                                # 10 GeV
MC = str(REPO.parent / "XTCAV_analysis" / "sim2real" / "results" / "tier1_sim_scans" / "{}" / "machine_config.json")


def spectrometer_quads(run):
    """kG of Q0D / Q1D / Q2D as the fits use them (run_stageE_fit.session_setup: E331 = the 06:40 list with the two
    outer supplies swapped; E300 = the run's own)."""
    vm = json.loads(Path(MC.format("E331_16021" if run.startswith("E331") else run)).read_text())["quad_mappings"]["value_match"]
    q = {k: vm[k + "kG"]["kG"] for k in S_QUAD}
    return {"Q0D": q["Q2D"], "Q1D": q["Q1D"], "Q2D": q["Q0D"]} if run.startswith("E331") else q


def y_matrix(s0, s1, quads):
    """2x2 vertical transfer matrix from s0 to s1 (drifts and the thick quads in between; +kG focuses in x)."""
    m, s = np.eye(2), s0
    for name in sorted(S_QUAD, key=S_QUAD.get):
        a = S_QUAD[name]
        if a < s0 or a + 1.0 > s1:
            continue
        m = np.array([[1, a - s], [0, 1]]) @ m
        k = -quads[name] / BRHO_KGM                                # vertical focusing strength [1/m^2], 1 m long
        r = np.sqrt(abs(k))
        q = np.array([[np.cos(r), np.sin(r) / r], [-r * np.sin(r), np.cos(r)]]) if k > 0 else \
            np.array([[np.cosh(r), np.sinh(r) / r], [r * np.sinh(r), np.cosh(r)]])
        m, s = q @ m, a + 1.0
    return np.array([[1, s1 - s], [0, 1]]) @ m


def incoming_at_screen(eta, err, quads):
    """Least-squares (eta, eta') at BPM 3156 from the four BPM dispersions -> the dispersion they carry to the screen
    (the dipole's own term not included), its error, and chi2 (2 degrees of freedom)."""
    s0 = S_BPM[YBPMS[0]]
    A = np.array([y_matrix(s0, S_BPM[c], quads)[0] for c in YBPMS])
    w = 1 / np.asarray(err) ** 2
    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    x = cov @ A.T @ (w * np.asarray(eta))
    g = y_matrix(s0, S_SCREEN, quads)[0]
    return float(g @ x), float(np.sqrt(g @ cov @ g)), float(np.sum(w * (A @ x - eta) ** 2))


def raw_centroids(run):
    """Per shot: energy-axis centroid [mm] of the raw-frame profile without the cut (baseline = the rows outside the
    beam's band) and with it; None if the profiles have not been extracted."""
    f = REPO / "results" / "stageG" / "anchor" / "energy_profiles" / f"{run}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    y, p, pc = d["y_mm"], d["prof"].astype(float), d["prof_cut"].astype(float)
    m = np.nanmean(pc, 0)
    rows = np.nonzero(m > 0.01 * m.max())[0]
    lo, hi = max(0, rows[0] - 10), min(len(y), rows[-1] + 11)
    outside = np.r_[0:lo, hi:len(y)]
    q = p[:, lo:hi] - np.median(p[:, outside], 1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([(q * y[lo:hi]).sum(1) / q.sum(1), (pc * y).sum(1) / pc.sum(1)], 1)


def iv(a, b, c):
    """Slope of a on b with c as the instrument."""
    return np.mean(a * c) / np.mean(b * c)


def estimates(r):
    x801, x2445, y = r[:, 0], r[:, 1], r[:, 2]
    k = ETA_801 / E_RATIO
    return np.array([ETA_2445 * abs(iv(y, x2445, x801)), k * abs(np.mean(y * x801) / np.mean(x801 ** 2)),
                     k / ETA_2445 * abs(np.mean(x2445 * x801) / np.mean(x801 ** 2))])


def boot(r, fn, n=400, seed=0):
    rng = np.random.default_rng(seed)
    e = np.array([fn(r[rng.integers(0, len(r), len(r))]) for _ in range(n)])
    return fn(r), e.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--ybpm", action="store_true")
    ap.add_argument("--bands", action="store_true")
    ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    runs = a.runs or sorted(p.stem for p in NPZ.glob("E3*_1*.npz") if "zpz" not in p.stem)
    out, lines = {}, []
    lines.append("run          shots  jitter at BC14 [%]   D ref. BC20 [mm]   D ref. BC14 [mm]   carried BC14->BC20   by scan third (D ref. BC20)")
    for run in runs:
        with np.load(NPZ / f"{run}.npz", allow_pickle=True) as f:       # every f[key] re-reads the file: load once
            z = {k: f[k] for k in ("states_scalar", "states_scalar_feature_names", "step", "scan_val", "good_image")
                 + (("states_projections_2d", "states_projection_y_edges") if a.bands else ())}
        r, s = residuals(z, ["BPMS_LI14_801_X", "BPMS_LI20_2445_X", "dtotr2_com_y_mm"], z["good_image"].astype(bool))
        if len(r) < 100:
            continue
        est, err = boot(r, estimates)
        thirds = []
        if np.ptp(s) > 0:
            q = np.quantile(s, [1 / 3, 2 / 3])
            for m in (s <= q[0], (s > q[0]) & (s <= q[1]), s > q[1]):
                thirds.append(float(estimates(r[m])[0]) if m.sum() > 60 else None)
        jit = 100 * 1.4826 * np.median(np.abs(r[:, 0])) / ETA_801
        out[run] = {"shots": int(len(r)), "jitter_bc14_pct": float(jit), "D_ref_bc20_mm": [float(est[0]), float(err[0])],
                    "D_ref_bc14_mm": [float(est[1]), float(err[1])], "carried": [float(est[2]), float(err[2])], "D_ref_bc20_by_scan_third": thirds}
        lines.append(f"{run:11s} {len(r):6d}  {jit:8.3f}            {est[0]:5.1f} +- {err[0]:4.1f}      {est[1]:5.1f} +- {err[1]:4.1f}      {est[2]:5.2f} +- {err[2]:4.2f}        "
                     + "  ".join("  -  " if t is None else f"{t:5.1f}" for t in thirds))
        rc = raw_centroids(run) if a.raw else None
        if rc is not None:
            names = [str(n) for n in z["states_scalar_feature_names"]]
            zz = {"states_scalar_feature_names": names + ["raw_uncut", "raw_cut"], "step": z["step"], "scan_val": z["scan_val"],
                  "states_scalar": np.concatenate([z["states_scalar"].astype(float), rc], 1)}
            txt_raw = []
            for col, label in (("raw_uncut", "no cut"), ("raw_cut", "with the cut")):
                rr, sr = residuals(zz, ["BPMS_LI14_801_X", "BPMS_LI20_2445_X", col], z["good_image"].astype(bool))
                e, de = boot(rr, estimates)
                th = []
                if np.ptp(sr) > 0:
                    q = np.quantile(sr, [1 / 3, 2 / 3])
                    th = [float(estimates(rr[m])[0]) for m in (sr <= q[0], (sr > q[0]) & (sr <= q[1]), sr > q[1]) if m.sum() > 60]
                out[run][f"D_{col}"] = {"ref_bc20": [float(e[0]), float(de[0])], "ref_bc14": [float(e[1]), float(de[1])], "by_scan_third": th,
                                         "centroid_rms_um": float(1e3 * 1.4826 * np.median(np.abs(rr[:, 2])))}
                txt_raw.append(f"{label}: D ref. BC20 {e[0]:5.1f} +- {de[0]:4.1f}, ref. BC14 {e[1]:5.1f} +- {de[1]:4.1f} (thirds " + " ".join(f"{t:4.0f}" for t in th) + ")")
            lines.append("    raw frames, " + "; ".join(txt_raw))
        if a.bands:
            names = [str(n) for n in z["states_scalar_feature_names"]]
            bd = band_readings(z)
            zz = {"states_scalar_feature_names": names + ["band_lo", "band_hi", "w_lo"], "step": z["step"], "scan_val": z["scan_val"],
                  "states_scalar": np.concatenate([z["states_scalar"].astype(float), bd], 1)}
            rb, _ = residuals(zz, ["BPMS_LI14_801_X", "BPMS_LI20_2445_X", "band_lo", "band_hi", "w_lo"], z["good_image"].astype(bool))
            w = float(np.nanmean(bd[:, 2])); gap = float(np.nanmean(bd[:, 1] - bd[:, 0]))

            def fn(q):
                s_lo, s_hi, s_w = (ETA_2445 * iv(q[:, k], q[:, 1], q[:, 0]) for k in (2, 3, 4))
                return np.array([abs(s_lo), abs(s_hi), abs(w * s_lo + (1 - w) * s_hi), abs(w * s_lo + (1 - w) * s_hi - gap * s_w), 1e-3 * s_w])
            e, de = boot(rb, fn)
            out[run]["bands"] = {"shots": int(len(rb)), "weight_lo": w, "gap_mm": gap, "D_lo": [float(e[0]), float(de[0])], "D_hi": [float(e[1]), float(de[1])],
                                 "D_bands": [float(e[2]), float(de[2])], "D_plain_from_bands": [float(e[3]), float(de[3])], "dweight_per_0p1pct": [float(e[4]), float(de[4])]}
            lines.append(f"    bands ({len(rb)} shots; low-y band holds {w:.2f} of the intensity, {gap:.2f} mm apart): D low-y band {e[0]:5.1f} +- {de[0]:4.1f}, "
                         f"high-y band {e[1]:5.1f} +- {de[1]:4.1f}, weighted {e[2]:5.1f} +- {de[2]:4.1f} mm; plain centroid rebuilt from the bands {e[3]:5.1f}; "
                         f"weight change {e[4]:+.4f} +- {de[4]:.4f} per 0.1 % energy")
        if a.ybpm:
            for c in YBPMS:
                rr, _ = residuals(z, ["BPMS_LI14_801_X", "BPMS_LI20_2445_X", c], np.ones(len(z["step"]), bool))
                e, de = boot(rr, lambda q: np.array([ETA_2445 * iv(q[:, 2], q[:, 1], q[:, 0])]))
                out[run][c] = [float(e[0]), float(de[0])]
            eta, err = [out[run][c][0] for c in YBPMS], [out[run][c][1] for c in YBPMS]
            inc, dinc, chi2 = incoming_at_screen(eta, err, spectrometer_quads(run))
            out[run]["incoming_at_screen_mm"] = [inc, dinc, chi2]
            lines.append("    vertical dispersion at BPM " + ", ".join(f"{c[10:-2]} {v:+5.1f}" for c, v in zip(YBPMS, eta))
                         + f" mm -> carried to the screen {inc:+6.1f} +- {dinc:4.1f} mm (chi2 {chi2:.0f} / 2); with the dipole's {D_DIPOLE:.1f}: {D_DIPOLE + inc:5.1f} mm")
    for sess in ("E331", "E300"):
        ks = [k for k in out if k.startswith(sess)]
        if not ks:
            continue
        keys = [("D_ref_bc20_mm", "D ref. BC20"), ("D_ref_bc14_mm", "D ref. BC14"), ("carried", "carried BC14->BC20")]
        if a.bands:
            keys += [("D_bands", "D bands"), ("D_lo", "D low-y band"), ("D_hi", "D high-y band")]
        if a.ybpm:
            keys += [("incoming_at_screen_mm", "carried to the screen")]
        if a.raw and all("D_raw_uncut" in out[k] for k in ks):
            keys += [("raw_uncut", "D raw frames, no cut"), ("raw_cut", "D raw frames, cut")]
        for key, label in keys:
            if key.startswith("raw_"):
                src = [{key: out[k][f"D_{key}"]["ref_bc20"]} for k in ks]
            else:
                src = [out[k]["bands"] if key in ("D_bands", "D_lo", "D_hi") else out[k] for k in ks]
            v = np.array([q[key][0] for q in src]); e = np.array([q[key][1] for q in src])
            w = 1 / e ** 2
            lines.append(f"{sess} {label:20s}: weighted mean {np.sum(w * v) / np.sum(w):6.2f}, median {np.median(v):6.2f}, "
                         f"mean {v.mean():6.2f} +- {v.std(ddof=1) / np.sqrt(len(v)):4.2f}, run scatter (std) {v.std(ddof=1):5.2f}, "
                         f"scatter / statistical error {v.std(ddof=1) / np.median(e):4.1f}  ({len(v)} runs)")
            out[f"{sess}_{key}"] = {"weighted_mean": float(np.sum(w * v) / np.sum(w)), "median": float(np.median(v)), "mean": float(v.mean()),
                                    "run_std": float(v.std(ddof=1))}
    txt = "\n".join(lines)
    print(txt)
    d = REPO / "results" / "stageG" / "anchor"
    (d / "screen_dispersion_jitter.txt").write_text(txt + "\n")
    (d / "screen_dispersion_jitter.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
