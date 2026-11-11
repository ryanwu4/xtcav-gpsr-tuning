"""Pilot analysis (docs/stageG_log.md 11-10): a smooth model of the drive-witness spacing at XTCAVF over (L1 phase,
L2 phase, laser delay) per injector preset, and where it matches the measured E331 separations.

  python scripts/stageG_pilot_analysis.py            -> results/stageG/pilot/{summary.json, e331_match.txt}
Model: polynomial of total degree <= DEG in (L1, L2) whose coefficients are linear in the delay, least squares on
the preset's rows with the readback sextupoles; quality = leave-one-out error for rows with |spacing| < 400 um.
E331: measured energy-gated separation per scan step (score.json of the prior-state probe) against the model at the
step's prior L1, delay and L2 + shift; per run the L2 shift (one number for the whole scan) that brings the model
onto the measured separations."""
import glob
import json
from pathlib import Path

import numpy as np

XG = Path(__file__).resolve().parents[1]
PILOT = XG / "data" / "s2e_pilot_2026-11-10"
PRIOR = XG / "data" / "s2e_efb4_E331_prior"
OUT = XG / "results" / "stageG" / "pilot"
DEG = 4
DELAY = "distgen:t_dist:dists:d2:avg_t:value"


def load_pilot():
    meta = {r["idx"]: r for r in json.loads((PILOT / "pilot.json").read_text())["rows"]}
    rows = []
    for f in sorted(glob.glob(str(PILOT / "sample_*.json"))):
        d = json.loads(Path(f).read_text()); s = d["specs"]; m = meta[d["idx"]]
        rows.append({**m, "spacing": 1e6 * s["XTCAVF"]["bunchSpacing"], "sz_d": 1e6 * s["XTCAVF"]["sigma_z_rms_drive"],
                     "sz_w": 1e6 * s["XTCAVF"]["sigma_z_rms_witness"], "T": s["XTCAVF"]["transmission_total"],
                     "sp14": 1e6 * s["BL14888"]["bunchSpacing"], "sp11": 1e6 * s["BL11356"]["bunchSpacing"]})
    return rows


def design(l1, l2, dl):
    x, y, t = (np.asarray(l1) + 21.75) / 5.25, (np.asarray(l2) + 39.0) / 13.0, (np.asarray(dl) - 9.25) / 2.75
    cols = [x**i * y**j for i in range(DEG + 1) for j in range(DEG + 1 - i)]
    return np.column_stack(cols + [c * t for c in cols])


def fit(rows, key="spacing"):
    A = design([r["L1PhaseSet"] for r in rows], [r["L2PhaseSet"] for r in rows], [r["delay_ps"] for r in rows])
    y = np.array([r[key] for r in rows])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    H = A @ np.linalg.pinv(A)
    loo = (y - A @ coef) / (1 - np.clip(np.diag(H), 0, 0.99))
    return coef, loo, y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_pilot()
    models, summ = {}, {}
    for preset in ("E331like", "E300like"):
        R = [r for r in rows if r["preset"] == preset and r["sextupoles"] == "readback"]
        coef, loo, y = fit(R)
        near = np.abs(y) < 400
        models[preset] = coef
        summ[preset] = {"n": len(R), "loo_rms_all_um": float(np.sqrt(np.mean(loo**2))), "loo_rms_near_um": float(np.sqrt(np.mean(loo[near]**2))),
                        "n_near": int(near.sum())}
        print(preset, summ[preset])
    S = lambda preset, l1, l2, dl: design(l1, l2, dl) @ models[preset]
    # golden-sextupole slice vs the readback slice at the same points
    g = {r["point"]: r for r in rows if r["sextupoles"] == "golden"}
    rb = {r["point"]: r for r in rows if r["preset"] == "E331like" and r["sextupoles"] == "readback" and abs(r["delay_ps"] - 8.8) < 0.01}
    d = np.array([g[p]["spacing"] - rb[p]["spacing"] for p in g])
    summ["golden_minus_readback_spacing_um"] = {"median": float(np.median(d)), "rms": float(np.sqrt(np.mean(d**2))), "max_abs": float(np.abs(d).max())}
    print("golden - readback sextupoles, spacing:", summ["golden_minus_readback_spacing_um"])

    # E331 measured separations
    score = json.loads((PRIOR / "score.json").read_text())["rows"]
    man = {r["idx"]: r for r in json.loads((PRIOR / "manifest.json").read_text())}
    lines, per_run = [], {}
    for run in sorted({r["run"] for r in score}):
        rr = [r for r in score if r["run"] == run]
        l1 = np.array([man[r["idx"]]["knobs"]["L1PhaseSet"] for r in rr]); l2 = np.array([man[r["idx"]]["knobs"]["L2PhaseSet"] for r in rr])
        dl = np.array([man[r["idx"]]["injector"][DELAY] for r in rr]); meas = np.array([r["sep_meas_um"] for r in rr])
        shifts = np.arange(-12.0, 12.01, 0.05)
        cost = [np.sqrt(np.mean((S("E331like", l1, l2 + s, dl) - meas) ** 2)) for s in shifts]
        k = int(np.argmin(cost))
        per_run[run] = {"L1_deg": float(l1[0]), "delay_ps": float(dl[0]), "L2_prior_min": float(l2.min()), "L2_prior_max": float(l2.max()),
                        "meas_sep_um": [float(meas.min()), float(np.median(meas)), float(meas.max())],
                        "model_at_prior_um": [float(v) for v in np.percentile(S("E331like", l1, l2, dl), [0, 50, 100])],
                        "L2_shift_deg": float(shifts[k]), "rms_after_um": float(cost[k]), "rms_at_prior_um": float(cost[int(np.argmin(np.abs(shifts)))]),
                        "L2_match_min": float(l2.min() + shifts[k]), "L2_match_max": float(l2.max() + shifts[k])}
        p = per_run[run]
        lines.append(f"{run}: L1 {p['L1_deg']:6.2f} delay {p['delay_ps']:5.2f} L2 prior {p['L2_prior_min']:6.1f}..{p['L2_prior_max']:6.1f} | measured sep "
                     f"{p['meas_sep_um'][0]:5.0f} / {p['meas_sep_um'][1]:5.0f} / {p['meas_sep_um'][2]:5.0f} um | model at prior {p['model_at_prior_um'][0]:5.0f} / "
                     f"{p['model_at_prior_um'][1]:5.0f} / {p['model_at_prior_um'][2]:5.0f} (rms {p['rms_at_prior_um']:4.0f}) | L2 shift {p['L2_shift_deg']:+5.2f} deg "
                     f"-> rms {p['rms_after_um']:4.0f} um, L2 {p['L2_match_min']:6.1f}..{p['L2_match_max']:6.1f}")
    (OUT / "e331_match.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    sh = np.array([p["L2_shift_deg"] for p in per_run.values()])
    summ["E331"] = {"runs": per_run, "L2_shift_median_deg": float(np.median(sh)), "L2_shift_range_deg": [float(sh.min()), float(sh.max())],
                    "L1_range_deg": [min(p["L1_deg"] for p in per_run.values()), max(p["L1_deg"] for p in per_run.values())],
                    "L2_match_range_deg": [min(p["L2_match_min"] for p in per_run.values()), max(p["L2_match_max"] for p in per_run.values())]}
    print("E331 L2 shift median", summ["E331"]["L2_shift_median_deg"], "range", summ["E331"]["L2_shift_range_deg"], "| matched L2 range", summ["E331"]["L2_match_range_deg"])
    # E300: measured separation per step (tier-0 features), L1 at the readback anchor, L2 = the fits' prior reference
    # + the scan value (scan gain 1); the laser delay was not recorded, so the L2 shift is given for three delays
    T0 = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results")
    e300 = {"15668": ("TEST_15668", -40.35), "15671": ("E300_15671", -38.35), "15673": ("E300_15673", -37.9)}
    lines, per_run = [], {}
    for run, (ds, l2_ref) in e300.items():
        mc = json.loads((T0 / "tier1_sim_scans" / ds / "machine_config.json").read_text())
        z = np.load(T0 / "tier0_real_features" / ds / "features.npz", allow_pickle=True)
        step, sv, sep = np.asarray(z["step"]), np.asarray(z["scan_val"], float), np.asarray(z["eg_sep_mean_um"], float)
        us = np.unique(step)
        meas = np.array([np.nanmedian(sep[step == u]) for u in us]); l2 = l2_ref + np.array([np.nanmedian(sv[step == u]) for u in us])
        l1 = np.full(len(us), float(mc["L1_anchor_deg"]))
        per_run[run] = {"L1_deg": float(l1[0]), "L2_prior": [float(l2.min()), float(l2.max())], "meas_sep_um": [float(meas.min()), float(np.median(meas)), float(meas.max())], "by_delay": {}}
        for dl in (7.9, 9.0, 10.3):
            shifts = np.arange(-12.0, 12.01, 0.05)
            cost = [np.sqrt(np.mean((S("E300like", l1, l2 + sh_, np.full(len(us), dl)) - meas) ** 2)) for sh_ in shifts]
            k = int(np.argmin(cost))
            per_run[run]["by_delay"][str(dl)] = {"L2_shift_deg": float(shifts[k]), "rms_after_um": float(cost[k]), "rms_at_prior_um": float(cost[int(np.argmin(np.abs(shifts)))]),
                                                 "L2_match": [float(l2.min() + shifts[k]), float(l2.max() + shifts[k])]}
        pr = per_run[run]
        lines.append(f"{run}: L1 {pr['L1_deg']:6.2f} L2 prior {pr['L2_prior'][0]:6.1f}..{pr['L2_prior'][1]:6.1f} | measured sep {pr['meas_sep_um'][0]:4.0f} / {pr['meas_sep_um'][1]:4.0f} / {pr['meas_sep_um'][2]:4.0f} um | "
                     + " | ".join(f"delay {dl}: shift {v['L2_shift_deg']:+5.2f} deg, rms {v['rms_at_prior_um']:4.0f} -> {v['rms_after_um']:3.0f} um, L2 {v['L2_match'][0]:6.1f}..{v['L2_match'][1]:6.1f}" for dl, v in pr["by_delay"].items()))
    (OUT / "e300_match.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    summ["E300"] = {"runs": per_run}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
