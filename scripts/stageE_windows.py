"""Stage E: model-free fitting windows for the E331 runs (Ryan, 2026-11-02).

The S2E agreement rule of Stage D3 keeps no E331 step (S2E at the readback L1 gives 2-3x the real
separations far from compression and puts screen full compression on the other side of the BC14
peak; on the +90 deg runs the energy gate does not split drive from witness). Instead, per run:

  - deep compression is dropped: from DEEP_MARGIN_DEG before the screen full compression (real
    drive-witness separation minimum) through the BC14 BLEN peak and beyond. The separation
    minimum is taken from the PAIR's -90 deg run (whose energy gate works), as its distance from
    that run's BC14 peak, and applied to both runs of the pair relative to their own BC14 peaks
    (BLEN changes within a run are reliable; levels are not compared between runs);
  - steps whose image overflows the 300x160 analysis grid are dropped (median signal fraction
    inside a COM-centred grid window < MIN_CAPTURE, from the daq2npz per-shot images);
  - the TCAV-off run 16035 gets the median pair distance;
  - steps where the BC14 energy feedback does not hold the energy are dropped (Ryan, 11-03, after the
    audit): 14-4 / 14-6 PDES half-angle outside [BC14_MIN_ANGLE, 180 - BC14_MIN_ANGLE] (saturated) or
    the BC14 centre BPM (LI14 801 x) median more than BC14_BPM_TOL_MM from the run median (feedback
    lagging / recovering); the sim holds the BC14 energy at every step.
L2 reference: the BC14-peak anchoring (results/stageE/l2ref_bc14.json), unchanged.
Held out (Ryan, 11-02): per E331 run the first 2 and last 2 window steps and 2 adjacent steps in the
middle are NOT fitted and are scored as checks ("heldout_steps"; "kept_steps" = the fitted rest).

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_windows.py
-> results/stageE/step_selection.json (streaked runs), results/stageE/off_run_window.json (16035)
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageD3_step_select import per_step  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageE"
S2R = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results")
NPZ = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/daq2npz/out")
MAT = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis")
L2REF = json.loads((OUT / "l2ref_bc14.json").read_text())
PAIRS = [("16021", "16022"), ("16024", "16023"), ("16025", "16027"), ("16029", "16028"),
         ("16030", "16032"), ("16034", "16033")]          # (+90 run, -90 run), same L1 / PSDL setpoint
DEEP_MARGIN_DEG, MIN_CAPTURE = 1.0, 0.98
BC14_MIN_ANGLE, BC14_BPM_TOL_MM = 10.0, 1.0
HOLD_END, HOLD_MID = 2, 2


def mc(run):
    return json.loads((S2R / "tier1_sim_scans" / f"E331_{run}" / "machine_config.json").read_text())


def bc14_centre(m):
    sv, b = np.asarray(m["L2_scan_vals_deg"]), np.asarray(m["bc14_blen_per_step"])
    return float(np.mean(sv[b >= 0.97 * np.nanmax(b)]))


def capture(run, n):
    """Per-step median fraction of each shot's signal inside a COM-centred 300 x 160 px window."""
    d = np.load(NPZ / f"E331_{run}.npz", allow_pickle=True)
    P, st, g = d["states_projections_2d"][:, 0], d["step"], d["good_image"].astype(bool)
    out = np.full(n, np.nan)
    for s in range(1, n + 1):
        idx = np.where(g & (st == s))[0][::3]
        f = [np.nansum(P[i, 128 - 75:128 + 75, 128 - 80:128 + 80]) / np.nansum(P[i]) for i in idx
             if np.isfinite(P[i]).all()]
        if f:
            out[s - 1] = float(np.median(f))
    return out


def bc14_feedback(run, n):
    """Per step: BC14 feedback pair half-angle [deg] (14-6 minus 14-4 PDES over 2) and the LI14 801 x
    BPM median minus its run median [mm], from the DAQ .mat."""
    import scipy.io as sio
    name = f"E331_{run}"
    d = sio.loadmat(str(MAT / name / f"{name}.mat"), simplify_cells=True)["data_struct"]
    sc = d["scalars"]
    st = np.asarray(sc["steps"], int)
    kl = sc["nonBSA_List_LINAC_L2KLYS"]
    half = 0.5 * (np.asarray(kl["LI14_KLYS_61_PDES"], float) - np.asarray(kl["LI14_KLYS_41_PDES"], float))
    bpm = np.asarray(sc["BSA_List_S14"]["BPMS_LI14_801_X"], float)
    ang = np.array([np.nanmedian(half[st == s]) for s in range(1, n + 1)])
    b = np.array([np.nanmedian(bpm[st == s]) for s in range(1, n + 1)])
    return ang, b - np.nanmedian(b)


def sep_min_distance(run):
    """Distance [deg of scan] from the run's real separation minimum to its BC14 peak."""
    m = mc(run)
    sv = np.asarray(m["L2_scan_vals_deg"])
    R = np.load(S2R / "tier0_real_features" / f"E331_{run}" / "features.npz")
    sign = {"+90": 1.0, "-90": -1.0}[m["xtcav_sign"]]
    rp = per_step(R["eg_sep_median_um"], R["step"], R["streak_sign"], len(sv), sign)[0]
    return abs(bc14_centre(m) - float(sv[int(np.nanargmin(rp))])), rp


def window(run, dist):
    m = mc(run)
    sv = np.asarray(m["L2_scan_vals_deg"])
    c = bc14_centre(m)
    cap = capture(run, len(sv))
    ang, dbpm = bc14_feedback(run, len(sv))
    held_e = (ang >= BC14_MIN_ANGLE) & (ang <= 180.0 - BC14_MIN_ANGLE) & (np.abs(dbpm) <= BC14_BPM_TOL_MM)
    # under-compressed side = scan values below the BC14 peak (L2 = L2_ref + scan for every run)
    win0 = [i for i in range(len(sv)) if sv[i] < c - dist - DEEP_MARGIN_DEG and cap[i] >= MIN_CAPTURE]
    win = sorted(i for i in win0 if held_e[i])
    mid = len(win) // 2
    held = sorted(set(win[:HOLD_END] + win[-HOLD_END:] + win[mid - HOLD_MID // 2: mid - HOLD_MID // 2 + HOLD_MID]))
    keep = [i for i in win if i not in held]
    return {"dataset": f"E331_{run}", "sign": m["xtcav_sign"], "l2ref_real_deg": L2REF[f"E331_{run}"],
            "bc14_centre_scan": c, "deep_from_bc14_deg": dist + DEEP_MARGIN_DEG,
            "capture": cap.tolist(), "window_steps": win, "heldout_steps": held, "kept_steps": keep,
            "bc14_dropped": [i for i in win0 if not held_e[i]], "bc14_half_angle_deg": ang.tolist(),
            "bpm801_dev_mm": dbpm.tolist(),
            "kept_scan_deg": [float(sv[i]) for i in keep], "n_kept": len(keep), "scan_vals_deg": sv.tolist()}


def main():
    res, dists = {}, []
    for plus, neg in PAIRS:
        d, _ = sep_min_distance(neg)
        dists.append(d)
        for run in (plus, neg):
            res[f"E331_{run}"] = {**window(run, d), "pair": [plus, neg], "sep_min_dist_pair_deg": d,
                                  "sep_min_dist_own_deg": sep_min_distance(run)[0]}
            r = res[f"E331_{run}"]
            print(f"E331_{run} ({r['sign']}): separation minimum {d:.2f} deg before BC14 (own run "
                  f"{r['sep_min_dist_own_deg']:.2f}); window {len(r['window_steps'])}, held out "
                  f"{r['heldout_steps']}, fitted {r['n_kept']} steps, BC14 feedback drops {r['bc14_dropped']}, scan "
                  f"{min(r['kept_scan_deg'], default=np.nan):+.2f}..{max(r['kept_scan_deg'], default=np.nan):+.2f}",
                  flush=True)
    (OUT / "step_selection.json").write_text(json.dumps(res, indent=1))
    off = window("16035", float(np.median(dists)))
    off["l2_ref"] = L2REF["E331_16035"]
    (OUT / "off_run_window.json").write_text(json.dumps(off, indent=1))
    print(f"E331_16035 (off): median pair distance {np.median(dists):.2f} deg; kept {off['n_kept']} steps, "
          f"BC14 feedback drops {off['bc14_dropped']}")


if __name__ == "__main__":
    main()
