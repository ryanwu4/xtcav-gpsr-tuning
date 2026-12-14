"""The L2 drift of 12-03 seen in PVs (Ryan 12-04: is the fitted phase shift over the day in any PV we read?).

The D1203 fits' L2 block offsets fall ~4 deg from 14:30 to 22:00 while L2 PDES rises ~4.5 deg, so the beam's
effective L2 phase stays within +-0.6 deg. The L2 phase readbacks (sector SBST PHAS, station PHAS) follow PDES within
+-0.5 deg, so they cannot see it. The BC14 energy budget can: BC14's energy is held (BPM 14-801 flat), L2's station
amplitudes are flat, so if the beam's L2 phase followed PDES the energy feedback pair 14-4 / 14-5 would have had to take
out the extra gain. Per step, the live model's L2 energy gain (SIOC:SYS1:ML02:AO922, computed from the klystron
readbacks; AO930 "fudge" = 4165 MeV / AO922 exactly, no extra information) is regressed as
    AO922 = c0 cos(PDES) + c1 cos(h) + c2,   h = (14-4 PDES - 14-5 PDES) / 2
and the beam's L2 phase is the phase that gives the held gain 4165 MeV with the pair where it was:
    cos(phi_beam) = (4165 - c1 cos(h) - c2) / c0;   hidden drift = phi_beam - PDES (its mean removed).
Assumes the drift is in phase, not amplitude (a 4 % amplitude loss would look the same in energy; the station AMPL
readbacks move < 1 %). Compared per fitted block with the fit's L2 block offsets; also the laser heater power meter.

  python scripts/stageG_d1203_l2_drift.py [--fit results/stageE/fits/D1203_H_r1.json]
-> results/stageG/d1203/l2_drift.{json,png}
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REC = REPO.parent / "facet2-twobunch-rl-deploy/data/srv01/2026-12-03_S5"
SEL = REPO / "results/stageG/d1203/selection.json"
OUT = REPO / "results/stageG/d1203"
E_L2_MEV = 4165.0      # the live model's held L2 gain (AO930 x AO922 at every step)


def med(d, group, key):
    v = ((d.get(group) or {}).get(key) or {}).get("median")
    return np.nan if v is None or v <= -9999 else float(v)


def steps(t0=13.0, t1=23.5):
    rows = []
    for f in sorted(REC.glob("step_*.json")):
        hms = f.stem.split("_")[1]
        t = int(hms[:2]) + int(hms[2:4]) / 60 + int(hms[4:6]) / 3600
        if not t0 <= t <= t1:
            continue
        d = json.loads(f.read_text())
        if not d.get("valid"):
            continue
        rows.append({"t": t, "pdes": med(d, "phases", "LI12:SBST:1:PDES"),
                     "sbst": np.nanmean([med(d, "phases", f"LI1{s}:SBST:1:PHAS") for s in (2, 3, 4)]),
                     "ao922": med(d, "drift", "SIOC:SYS1:ML02:AO922"), "ao930": med(d, "drift", "SIOC:SYS1:ML02:AO930"),
                     "h": 0.5 * (med(d, "drift", "LI14:KLYS:41:PDES") - med(d, "drift", "LI14:KLYS:51:PDES")),
                     "bpm801": med(d, "beam", "BPMS:LI14:801:XBR"), "lh_mJ": med(d, "beam", "PMTR:HT10:950:PWR"),
                     "l1": 0.5 * (med(d, "phases", "KLYS:LI11:11:FB:FAST_PACTBR") + med(d, "phases", "KLYS:LI11:21:FB:FAST_PACTBR"))})
    return {k: np.array([r[k] for r in rows], float) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="results/stageE/fits/D1203_H_r1.json")
    a = ap.parse_args()
    T = steps()
    t = T["t"]
    # steps where the live model holds L2 at its 4165 MeV (not the klystron tests, when its station list changes)
    ok = np.isfinite(T["pdes"]) & np.isfinite(T["h"]) & (np.abs(T["ao922"] * T["ao930"] - E_L2_MEV) < 5.0)
    X = np.stack([np.cos(np.radians(T["pdes"])), np.cos(np.radians(T["h"])), np.ones_like(t)], 1)
    c, *_ = np.linalg.lstsq(X[ok], T["ao922"][ok], rcond=None)
    rms = float(np.sqrt(np.mean((T["ao922"][ok] - X[ok] @ c) ** 2)))
    phib = -np.degrees(np.arccos(np.clip((E_L2_MEV - c[1] * np.cos(np.radians(T["h"])) - c[2]) / c[0], -1, 1)))
    hidden = np.where(ok, phib - T["pdes"], np.nan)
    fit = json.loads((REPO / a.fit).read_text())
    st = fit["fits"][0]["state"][0]
    gain = fit["fits"][0]["per_run"][next(iter(fit["fits"][0]["per_run"]))]["l2_gain"]
    fb = [b for b in json.loads(SEL.read_text()) if not b["heldout"]]
    blk = np.floor((t - 14.0) * 2).astype(int)
    tb = np.array([14 + b["block"] / 2 + 0.25 for b in fb])
    l2s = np.array(st["l2_shift_deg"])
    hb = np.array([np.nanmedian(hidden[blk == b["block"]]) for b in fb])
    hb -= hb.mean()
    pb = np.array([np.nanmedian([s["L2_pdes"] for s in b["steps"]]) for b in fb])
    eff = gain * (pb + 45.0) + l2s
    A = np.stack([hb, np.ones_like(hb)], 1)
    k, *_ = np.linalg.lstsq(A, l2s, rcond=None)
    loo = []
    for i in range(len(hb)):
        m = np.arange(len(hb)) != i
        ki, *_ = np.linalg.lstsq(A[m], l2s[m], rcond=None)
        loo.append(float(l2s[i] - A[i] @ ki))
    At = np.stack([tb, np.ones_like(tb)], 1)
    loo_t = []
    for i in range(len(tb)):
        m = np.arange(len(tb)) != i
        ki, *_ = np.linalg.lstsq(At[m], l2s[m], rcond=None)
        loo_t.append(float(l2s[i] - At[i] @ ki))
    out = {"fit": a.fit, "ao922_model": {"c_cosPDES": c[0], "c_cos_h": c[1], "c0": c[2], "rms_MeV": rms,
                                         "steps_used": int(ok.sum()), "steps": len(t)},
           "ao930_times_ao922_MeV": [float(np.nanmin(T["ao922"] * T["ao930"])), float(np.nanmax(T["ao922"] * T["ao930"]))],
           "blocks": [b["run"] for b in fb], "fit_l2_block_offset_deg": l2s.tolist(),
           "energy_budget_hidden_drift_deg": hb.tolist(), "fit_effective_l2_deg": eff.tolist(),
           "slope_offset_per_drift": float(k[0]), "r": float(np.corrcoef(hb, l2s)[0, 1]),
           "rms_resid_deg": float(np.sqrt(np.mean((l2s - A @ k) ** 2))), "loo_rms_deg": float(np.sqrt(np.mean(np.square(loo)))),
           "loo_rms_time_only_deg": float(np.sqrt(np.mean(np.square(loo_t)))),
           "sbst_phas_minus_pdes_deg": [float(np.nanpercentile(T["sbst"] - T["pdes"], q)) for q in (5, 50, 95)],
           "laser_heater_mJ_by_hour": {f"{h:.1f}": (float(np.nanmedian(T["lh_mJ"][(t >= h) & (t < h + 0.5)]))
                                                    if ((t >= h) & (t < h + 0.5)).any() else None) for h in np.arange(13, 23.5, 0.5)}}
    (OUT / "l2_drift.json").write_text(json.dumps(out, indent=1))
    print(f"AO922 = {c[0]:.0f} cos(PDES) + {c[1]:.0f} cos(h) + {c[2]:.0f} (rms {rms:.1f} MeV); AO930 x AO922 "
          f"{out['ao930_times_ao922_MeV']}")
    print("block            ", " ".join(f"{r:>6s}" for r in out["blocks"]))
    print("fit L2 offset    ", " ".join(f"{v:+6.2f}" for v in l2s))
    print("energy budget    ", " ".join(f"{v:+6.2f}" for v in hb))
    print("fit effective L2 ", " ".join(f"{v:+6.2f}" for v in eff))
    print(f"offset vs energy-budget drift: slope {k[0]:.2f}, r {out['r']:.3f}, rms {out['rms_resid_deg']:.2f}, "
          f"leave-one-out {out['loo_rms_deg']:.2f} deg (time alone: {out['loo_rms_time_only_deg']:.2f})")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(10, 11), sharex=True, constrained_layout=True)
    ax[0].plot(t, T["pdes"], "k.", ms=3, label="L2 PDES")
    ax[0].plot(t, T["sbst"], "C7.", ms=2, label="L2 sector PHAS (mean of LI12-14)")
    ax[0].set_ylabel("deg"), ax[0].legend(fontsize=8)
    ax[1].plot(t, hidden - np.nanmean(hidden[np.isin(blk, [b["block"] for b in fb])]), ".", c="C0", ms=3, alpha=0.5,
               label="energy budget, per step: beam L2 phase - PDES")
    ax[1].plot(tb, hb, "C0s-", label="energy budget, block median")
    ax[1].plot(tb, l2s, "C3o-", label=f"image fit: L2 block offset ({Path(a.fit).stem})")
    ax[1].plot(tb, eff, "C2^-", label=f"image fit: effective L2 = {gain:.2f} x (PDES + 45) + offset")
    ax[1].axhline(0, c="0.6", lw=0.5), ax[1].set_ylabel("deg"), ax[1].legend(fontsize=8), ax[1].set_ylim(-4, 4)
    ax[2].plot(t, T["h"], "C1.", ms=3, label="14-4 / 14-5 half-difference (BC14 energy feedback)")
    ax[2].set_ylabel("deg"), ax[2].legend(fontsize=8)
    a3 = ax[2].twinx()
    a3.plot(t, T["bpm801"], "C9.", ms=2), a3.set_ylabel("BPM 14-801 x (mm)", color="C9")
    ax[3].plot(t, T["lh_mJ"], "C5.", ms=3, label="laser heater power meter (mJ)")
    ax[3].plot(t, T["l1"] + 25, "C6.", ms=3, label="L1 phase readback + 25 (deg)")
    ax[3].legend(fontsize=8), ax[3].set_xlabel("12-03, hour")
    for x in ax:
        for x0, x1 in ((18 + 10 / 60, 19.0), (16 + 50 / 60, 17 + 5 / 60)):
            x.axvspan(x0, x1, color="0.92")
    fig.savefig(OUT / "l2_drift.png", dpi=90)
    print(OUT / "l2_drift.json")


if __name__ == "__main__":
    main()
