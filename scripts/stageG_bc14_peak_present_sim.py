"""Where the present simulation fully compresses the drive in BC14, against where a fit puts the measured BC14 peak (CPU).

Each E331 run's L2 reference puts the centre of its measured BC14 bunch-length plateau at model L2 = -33.0 deg, a number from
the old simulation (11-02: peak of the integral of the squared current profile at ENDBC14_2). The fit adds a session offset, a
shift per run and a scan gain on top. This script reads existing records only; nothing is tracked and nothing is fitted to images.

  1. In the present (energy-feedback) simulation, at which L2 phase is the drive's rms length after BC14 (BL14888) shortest?
     From the rows of the training campaigns energyfb_stage1 / 2a / 2b / 2c:
       global  sigma_z = sqrt(floor^2 + (slope * (L2 - peak))^2), with peak, the two slopes and the floor linear in the other
               settings, fitted to all rows;
       local   the same form with constant parameters, rows weighted by their distance to a run's fitted settings (in the
               settings that move the peak), rows within the L2 window only; interval from resampling the rows.
  2. At a probed fit: the model L2 the fit gives to each run's measured plateau centre (the run's L2 against scan value is a
     straight line through its probe rows), the measured monitor signal at the two ends of the fitted window relative to the
     run's maximum, and Bmad's drive and witness lengths after BC14 there.

  python scripts/stageG_bc14_peak_present_sim.py [--probe NAME] [--boot 200]
-> results/stageG/bc14_peak/{rows.npz, report_<probe>.txt, peak_<probe>.json}
"""
import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "bc14_peak"
CAMPAIGNS = REPO.parent / "twobunch-s2e-rl" / "data"
SETS = ["energyfb_stage1_2026-11-10", "energyfb_stage2a_2026-11-12", "energyfb_stage2b_2026-11-12", "energyfb_stage2c_2026-11-12"]
MC = str(REPO.parent / "XTCAV_analysis" / "sim2real" / "results" / "tier1_sim_scans" / "{}" / "machine_config.json")
DAQ = str(REPO.parent / "XTCAV_analysis" / "{0}" / "{0}.mat")
E300_DATASET = {"15668": "TEST_15668", "15671": "E300_15671", "15673": "E300_15673"}
L2REF = REPO / "results" / "stageE" / "l2ref_bc14.json"
ANCHOR = -33.0
PROBE = "s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit"
FE = ["L1PhaseSet", "L0BPhaseSet", "BC14EnergyOffset", "drive_fraction", "distgen:total_charge:value",
      "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value", "distgen:t_dist:dists:d2:avg_t:value",
      "laser_timing_ps", "GUNF:theta0_deg", "GUNF:rf_field_scale", "L0AF_phase_offset_deg", "SOL10111:solenoid_field_scale",
      "distgen:r_dist:sigma_xy:value"]
LOCAL = ["L1PhaseSet", "drive_fraction", "distgen:total_charge:value", "distgen:t_dist:dists:d1:sigma_t:value",
         "distgen:t_dist:dists:d2:sigma_t:value", "distgen:t_dist:dists:d2:avg_t:value", "laser_timing_ps", "BC14EnergyOffset"]
WINDOW = (-38.0, -26.0)


def _row(f):
    d = json.loads(Path(f).read_text())
    if not d.get("success"):
        return None
    k = {**d["knobs"], **d.get("injector_settings", {})}
    return [k["L2PhaseSet"]] + [k[n] for n in FE] + [d["specs"]["BL14888"]["sigma_z_rms_drive"] * 1e6]


def campaign_rows():
    cache = OUT / "rows.npz"
    if cache.exists():
        return np.load(cache)["rows"]
    rows = []
    for st in SETS:
        fs = sorted(glob.glob(str(CAMPAIGNS / st / "sample_?????.json")))
        with ProcessPoolExecutor(16) as ex:
            rows += [r for r in ex.map(_row, fs, chunksize=64) if r is not None]
        print(st, len(fs), flush=True)
    rows = np.array(rows, float)
    np.savez_compressed(cache, rows=rows, cols=np.array(["L2PhaseSet"] + FE + ["sigma_z_drive_um"]))
    return rows


def monitor(session, run):
    """(scan values, per-step medians of the BC14 bunch-length monitor) of a run."""
    if session == "E331":
        mc = json.loads(Path(MC.format(f"E331_{run}")).read_text())
        return np.array(mc["L2_scan_vals_deg"], float), np.array(mc["bc14_blen_per_step"], float)
    import scipy.io as sio
    ds = E300_DATASET[run]
    sc = sio.loadmat(DAQ.format(ds), simplify_cells=True)["data_struct"]["scalars"]
    st, b = np.asarray(sc["steps"], int), np.asarray(sc["BSA_List_S14"]["BLEN_LI14_888_BRAW"], float)
    sv = np.array(json.loads(Path(MC.format(ds)).read_text())["L2_scan_vals_deg"], float)
    return sv, np.array([np.nanmedian(b[st == k]) for k in np.unique(st)])


def v_shape(l2, peak, s_neg, s_pos, floor):
    d = l2 - peak
    return np.sqrt(floor**2 + (np.where(d < 0, s_neg, s_pos) * d)**2)


def fit_global(l2, Xs, y):
    n = Xs.shape[1]

    def parts(p):
        return (p[0] + Xs @ p[1:1 + n], np.exp(p[1 + n] + Xs @ p[2 + n:2 + 2 * n]),
                np.exp(p[2 + 2 * n] + Xs @ p[3 + 2 * n:3 + 3 * n]), np.exp(p[3 + 3 * n] + Xs @ p[4 + 3 * n:4 + 4 * n]))
    p0 = np.zeros(4 + 4 * n)
    p0[0], p0[1 + n], p0[2 + 2 * n], p0[3 + 3 * n] = -32.5, np.log(20.0), np.log(20.0), np.log(20.0)
    r = least_squares(lambda p: np.log(v_shape(l2, *parts(p))) - np.log(y), p0, loss="soft_l1", f_scale=0.2)
    return r.x, float(np.std(np.log(v_shape(l2, *parts(r.x))) - np.log(y)))


def fit_local(l2, y, w, p0=(-31.5, np.log(18.0), np.log(18.0), np.log(20.0))):
    res = lambda p: np.sqrt(w) * (np.log(v_shape(l2, p[0], np.exp(p[1]), np.exp(p[2]), np.exp(p[3]))) - np.log(y))
    return least_squares(res, p0, loss="soft_l1", f_scale=0.3).x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=PROBE, help="Bmad probe of a fit under data/")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--bandwidth", type=float, default=1.0, help="kernel width of the local fit, in sd of the campaign box")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R = campaign_rows()
    l2, X, y = R[:, 0], R[:, 1:-1], R[:, -1]
    mu, sg = X.mean(0), X.std(0)
    pg, rms = fit_global(l2, (X - mu) / sg, y)
    n = len(FE)
    lines = [f"campaign rows {len(R)} ({', '.join(SETS)})",
             f"global fit: rms log residual {rms:.3f}; drive rms length after BC14 shortest at L2 {pg[0]:.2f} deg at the mean of the box "
             f"(slopes {np.exp(pg[1 + n]):.1f} / {np.exp(pg[2 + 2 * n]):.1f} um per deg on the far / crest side, floor {np.exp(pg[3 + 3 * n]):.0f} um)",
             "  shift of that phase per sd of the box (deg): " + ", ".join(f"{f.split(':')[-2] if f.endswith(':value') else f} {pg[1 + i]:+.2f}"
                                                                           for i, f in enumerate(FE) if abs(pg[1 + i]) >= 0.05)]

    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    fit = json.loads((REPO / next(iter(probe["points"].values()))["fit"]).read_text())
    session = fit.get("sessions", ["E331"])[0]
    if session == "E331":
        ref = json.loads(L2REF.read_text())
        centres = {k[5:]: ANCHOR - v for k, v in ref.items()}
    else:                                              # E300 in the E331 convention: the fit's own BC14 centres
        centres = {k: float(v) for k, v in fit["session_priors"]["e300_peg"]["bc14_centre_scan"].items()}
    runs = {}
    for r in probe["rows"]:
        d = json.loads((pdir / f"sample_{r['idx']:05d}.json").read_text())
        k, s = {**d["knobs"], **d["injector_settings"]}, d["specs"]["BL14888"]
        runs.setdefault(r["run"], []).append((r["scan_deg"], k["L2PhaseSet"], s["sigma_z_rms_drive"] * 1e6, s["sigma_z_rms_witness"] * 1e6, [k[f] for f in FE]))
    J = [FE.index(f) for f in LOCAL]
    rng = np.random.default_rng(0)
    out = {"probe": a.probe, "session": session, "anchor_deg": ANCHOR, "global_peak_box_mean_deg": float(pg[0]), "runs": {}}
    lines += ["", f"probe {a.probe}",
              "run    L1      fitted window, model L2   plateau centre at   present simulation's drive minimum    centre - minimum   monitor / max   Bmad after BC14: drive, witness (um)",
              "                 (near -> far end)       scan    model L2    global   local [95 %]                 (local)            near    far    near -> far"]
    for run in sorted(runs):
        rr = sorted(runs[run])
        sc, l2r, sd, sw = (np.array([t[i] for t in rr]) for i in range(4))
        x = np.array(rr[0][4])
        gain, b = np.polyfit(sc, l2r, 1)
        centre = centres[run]
        at = gain * centre + b
        glob_peak = pg[0] + ((x - mu) / sg) @ pg[1:1 + n]
        w = np.exp(-0.5 * (((X[:, J] - x[J]) / (a.bandwidth * sg[J]))**2).sum(1))
        m = np.flatnonzero((l2 > WINDOW[0]) & (l2 < WINDOW[1]) & (w > 1e-4))
        p = fit_local(l2[m], y[m], w[m])
        bs = []
        for _ in range(a.boot):
            k = rng.choice(m, len(m))
            bs.append(fit_local(l2[k], y[k], w[k], p)[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sv, bl = monitor(session, run)
        sig = np.array([bl[np.abs(sv - s).argmin()] for s in sc]) / np.nanmax(bl)
        i, j = np.abs(sc - centre).argmin(), np.abs(sc - centre).argmax()
        out["runs"][run] = {"l1_deg": float(x[0]), "gain": float(gain), "plateau_centre_scan_deg": float(centre), "plateau_centre_model_l2_deg": float(at),
                            "drive_min_global_deg": float(glob_peak), "drive_min_local_deg": float(p[0]), "drive_min_local_ci95": [float(lo), float(hi)],
                            "local_rows_effective": float(w[m].sum()**2 / (w[m]**2).sum()), "window_model_l2_deg": [float(l2r[i]), float(l2r[j])],
                            "monitor_over_max": [float(sig[i]), float(sig[j])], "bmad_drive_um": [float(sd[i]), float(sd[j])],
                            "bmad_witness_um": [float(sw[i]), float(sw[j])]}
        lines.append(f"{run} {x[0]:6.2f}   {l2r[i]:7.2f} -> {l2r[j]:7.2f}       {centre:+6.2f}  {at:7.2f}     {glob_peak:7.2f}  {p[0]:7.2f} [{lo:6.2f}, {hi:6.2f}]"
                     f"       {at - p[0]:+5.2f}            {sig[i]:.2f}    {sig[j]:.2f}   {sd[i]:4.0f} -> {sd[j]:4.0f}, {sw[i]:3.0f} -> {sw[j]:3.0f}")
    q = out["runs"].values()
    at = np.array([r["plateau_centre_model_l2_deg"] for r in q])
    loc = np.array([r["drive_min_local_deg"] for r in q])
    glo = np.array([r["drive_min_global_deg"] for r in q])
    out["summary"] = {"plateau_centre_model_l2_median": float(np.median(at)), "plateau_centre_model_l2_range": [float(at.min()), float(at.max())],
                      "drive_min_local_median": float(np.median(loc)), "drive_min_local_range": [float(loc.min()), float(loc.max())],
                      "drive_min_global_median": float(np.median(glo)), "centre_minus_local_median": float(np.median(at - loc)),
                      "centre_minus_local_range": [float((at - loc).min()), float((at - loc).max())]}
    s = out["summary"]
    lines += ["", f"plateau centre as the fit places it: median {s['plateau_centre_model_l2_median']:.2f} deg, range {at.min():.2f} .. {at.max():.2f}",
              f"present simulation's drive minimum at the fitted settings: local median {s['drive_min_local_median']:.2f} ({loc.min():.2f} .. {loc.max():.2f}), "
              f"global median {s['drive_min_global_median']:.2f}; the anchor is {ANCHOR}",
              f"plateau centre minus drive minimum (local): median {s['centre_minus_local_median']:+.2f} deg, range {(at - loc).min():+.2f} .. {(at - loc).max():+.2f}"]
    (OUT / f"report_{a.probe}.txt").write_text("\n".join(lines) + "\n")
    (OUT / f"peak_{a.probe}.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
