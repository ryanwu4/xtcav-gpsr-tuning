"""A start state for an E331 fit on the other side of the witness's full compression (docs/stageG_log.md 11-18 05:10).

Takes a finished fit and a per-run reading of the bunch-length map made about it (stageG_efb_bunch_features.py read
--l1-offset X: L1 held at each run's DAQ anchor + X, the L2 shift and gain that match separation and both band widths)
and writes a carrier fit JSON whose state holds only the linac phases:
  L1    session offset X about the new prior centre, per-run shifts = what the map's 0.5 deg grid left over
  L2    per run, the map's phase at the middle of the fitted window, expressed with the fit's own scan gain
        (the BC14 pivot lies outside most windows, so "L2 at the pivot" and the gain trade almost freely; the
        window-centre phase is what the map determines); session offset = the new prior centre
  gain  the fit's
Machine inputs, FF settings, blur, streak and energy scale are not in the state, so a fit started from it
(run_stageE_fit.py --init-state) begins at their prior values, like the other fits.
The carrier also serves stageG_efb_make_probe.py / stageF_score_bmad_probe.py (state "fitted" = this start state).

  python scripts/stageG_efb_move_state.py --fit results/stageE/fits/E331_H_long_corr0.json \\
      --features results/stageG/anchor/bunch_features_E331_H_long_corr0_wide_trend_l1+0.5.json \\
      --map results/stageG/anchor/bunch_features_E331_H_long_corr0_wide.npz \\
      --l1 0.5 1 --l2 3.5 2 --tag E331_H_long_corr0_under_start
  with --e331-delay-tcav0 0.3: the injector-matched cathode delays in the carrier, L2 offsets moved to hold the separation
-> results/stageE/fits/<tag>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MC = "/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/E331_{}/machine_config.json"
DELAY_TCAV0 = {8.8: 8.16, 7.9: 7.41, 10.3: 8.91}      # run_stageE_fit.E331_DELAY_TCAV0
L2_DEG_PER_PS = 0.6                                    # L2 phase that holds the separation per ps of cathode delay on the
#                                                        under-compressed side (1.29 from the moments at the corrector-zero fit
#                                                        overshot: image separation 1.03 -> 1.18 x measured at the start state)


def raw_of(target, mu, bound):
    """The tanh-bounded parameter's raw value: target = mu + bound * tanh((raw - mu) / bound)."""
    return float(mu + bound * np.arctanh(np.clip((target - mu) / bound, -0.98, 0.98)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--choice", default="gain free")
    ap.add_argument("--l1", type=float, nargs=2, required=True, metavar=("MU", "SIGMA"), help="new L1 session prior")
    ap.add_argument("--l2", type=float, nargs=2, required=True, metavar=("MU", "SIGMA"), help="new L2 session prior")
    ap.add_argument("--e331-delay-tcav0", type=float, default=None, metavar="SIGMA",
                    help="the carrier uses the injector-matched cathode delays (run_stageE_fit.py --e331-delay-tcav0); "
                         "each run's L2 offset is moved by L2_DEG_PER_PS x its delay change")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.fit).read_text())
    f = min(d["fits"], key=lambda q: q["final_img_loss"])
    st = f["state"][0]
    feat = json.loads(Path(a.features).read_text())["runs"]
    z = np.load(a.map, allow_pickle=True)
    sp = d["session_priors"]
    n_sigma = sp["hard_sigma"]["E331"]
    b_gain = n_sigma * sp["gain_sigma"]["E331"]
    keys = [k.split("/")[1] for k in f["per_run"]]
    l1_new, l2_tot, gains = [], [], []
    for j, run in enumerate(keys):
        pr = f["per_run"][f"E331/{run}"]
        g = pr["l2_gain"]
        l1_fit = pr["l1_session_deg"] + st["l1_shift_deg"][j]
        l2_fit = pr["l2_session_deg"] + st["l2_shift_deg"][j]
        if run in feat and np.isfinite(feat[run][a.choice]["cost"]):
            b = feat[run][a.choice]
            c = float(np.mean(z["scan"][z["runs"] == run]))            # window-centre scan position about the pivot
            l1_new.append(l1_fit + b["dL1"])
            l2_tot.append(l2_fit + b["dL2"] + (b["gain"] - g) * c)     # same window-centre phase with the fit's gain
            if a.e331_delay_tcav0 is not None:
                label = json.loads(Path(MC.format(run)).read_text())["laser_separation_ps"]
                l2_tot[-1] += L2_DEG_PER_PS * (DELAY_TCAV0[label] - label)
        else:                                                         # the TCAV-off run: filled in below
            l1_new.append(None)
            l2_tot.append(None)
        gains.append(g)
    med1 = float(np.median([v for v in l1_new if v is not None]))
    med2 = float(np.median([v for v in l2_tot if v is not None]))
    l1_new = [med1 if v is None else v for v in l1_new]
    l2_tot = [med2 if v is None else v for v in l2_tot]
    (mu1, s1), (mu2, s2) = a.l1, a.l2
    new = {"l1_session_deg": raw_of(med1, mu1, n_sigma * s1), "l2_session_deg": raw_of(mu2, mu2, n_sigma * s2),
           "l1_shift_deg": [v - med1 for v in l1_new], "l2_shift_deg": [v - mu2 for v in l2_tot],
           "l2_gain_m1": [float(b_gain * np.arctanh(np.clip((g - 1.0) / b_gain, -0.98, 0.98))) for g in gains]}
    out = dict(d)
    out["tag"] = a.tag
    out["session_priors"] = {**sp, "l1": {"E331": [mu1, s1]}, "l2": {"E331": [mu2, s2]}}
    if a.e331_delay_tcav0 is not None:
        out["session_priors"]["e331_delay"] = {"mode": "tcav0", "sigma_ps": a.e331_delay_tcav0,
                                               "centres_ps": {str(k): v for k, v in DELAY_TCAV0.items()}}
    out["fits"] = [{"seed": f.get("seed", 0), "final_img_loss": 0.0, "state": [new],
                    "note": f"start state from {a.fit} moved by {a.features} ({a.choice}); stageG_efb_move_state.py"}]
    p = REPO / "results" / "stageE" / "fits" / f"{a.tag}.json"
    p.write_text(json.dumps(out))
    print(f"-> {p}")
    print(f"L1 session {med1:+.2f} (prior N({mu1:+.1f}, {s1}), limit +-{n_sigma * s1:.1f}); L2 session {mu2:+.2f} (prior N({mu2:+.1f}, {s2}))")
    print("run    L1 offset  L2 offset at the pivot  gain")
    for run, x1, x2, g in zip(keys, l1_new, l2_tot, gains):
        print(f"{run}  {x1:+6.2f}     {x2:+6.2f}               {g:.2f}")


if __name__ == "__main__":
    main()
