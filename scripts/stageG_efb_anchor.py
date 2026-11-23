"""Where do the E331 scans sit in L2 / L1 for an energy-feedback-frame surrogate? (Ryan 11-17: "justify new anchor
positions for the priors, including for L2".) With --session E300 the same for the three E300 runs (11-22); their
measured separations are not fit targets and are read from the tier-0 features (eg_sep_mean_um, mean of both signs).

The fit's own forward model (surrogate -> MFFF -> XTCAVF -> streaked screen image) at the prior state of a fit JSON
(input pulls, per-run L2 / L1 shifts zeroed, scan gains 1; blur and energy scale from the fit), evaluated on a grid of
the session offsets: L2 session offset x L1 session offset. Per fitted-window step and grid point: the image distance
to the measured image and the model's energy-gated separation in the measured image's slot (both as in
run_stageE_fit.score_full), and the L2 / L1 the step was evaluated at.

  --centres prior   prior centres of the fit's config (configs/fit_stageH_long_15673.yaml: golden mover offsets, L0B -15)
  --centres box     sextupole movers 0 and L0B -13 deg (the centre of the new training range; -13 = the E331 DAQ readback)
  --streak zero | fit   TCAV voltage fraction 0, or the fit JSON's fitted value
  --neutral-screen      energy-axis scale 1 and spectrometer-quad tweaks 0 (default: the fit JSON's fitted values); for
                        a fit JSON that is only a set-up carrier (a few-iteration run of the set-up to be scanned)
The fit JSON's set-up is used as it is (model, prior centres, FF settings incl. --ff-correctors-zero); its hard limits
on the session offsets and scan gains are switched off for the scan.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_efb_anchor.py scan --tag prior_centres --centres prior
  python scripts/stageG_efb_anchor.py read --tag prior_centres
-> results/stageG/anchor/<tag>.json, <tag>.txt

read: per run and L1 session offset
  image     the L2 session offset with the smallest mean image distance over the run's steps (parabola through the grid minimum)
  sep       the L2 shift that brings the model's separation onto the measured one (rms of log ratio, steps > 50 um, model
            floored at 5 um: the 11-04 free-anchor test's cost), scan gain 1
  sep+gain  the same with a free scan gain about the run's pivot (BC14 centre), from the run's separation-against-L2 curve
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "anchor"
MOVERS = [f"{s}_{a}Offset" for s in ("S1EL", "S2EL", "S2ER", "S1ER") for a in "xy"]


def scan(a):
    import torch
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_stageD2_reach as R
    import run_stageE_fit as F
    from stageF_make_bmad_probe import reset
    d = json.loads((REPO / a.fit).read_text())
    F.configure_from_fit(d)
    F.N_PARTICLES = a.n_particles
    if a.centres == "box":
        cfg = yaml.safe_load(R.CFGS[d["model"]].read_text())
        cfg["baseline_override"] = {**cfg.get("baseline_override", {}), **{k: 0.0 for k in MOVERS}, "L0BPhaseSet": -13.0}
        tmp = Path(tempfile.mkdtemp()) / R.CFGS[d["model"]].name
        tmp.write_text(yaml.safe_dump(cfg))
        R.CFGS[d["model"]] = tmp
    _, _, models, tgts, metas, runs_of = F.make_models([a.session], "A", "win", "cuda")
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    m, t, meta = models[0], tgts[0], metas[0]
    m.session_bound = m.l2_gain_bound = None                   # the grid sets the session offsets directly
    keys = list(m.s.norm["knob_keys"])
    lo, hi = np.asarray(m.s.norm["knob_low"], float), np.asarray(m.s.norm["knob_high"], float)
    i1, i2 = keys.index("L1PhaseSet"), keys.index("L2PhaseSet")
    B = m.base.shape[0]
    has = (t["images"].sum(dim=(-2, -1)) > 0).double()                     # (2, B)
    sep_meas = torch.nanmean(t["sep"], 0).cpu().numpy()
    cal = F.E331_CAL_SCALED if a.session == "E331" else F.CAL_DEDICATED
    if a.session == "E300":
        ds = {r["run"]: r["dataset"] for r in runs_of[0]}
        feats = {run: np.load(Path(F.SEP_FEATURES.format(d_)).with_name("features.npz")) for run, d_ in ds.items()}
        for k, q in enumerate(meta):
            f = feats[q["run"]]
            v = f["eg_sep_mean_um"][f["step"] == q["step"] + 1]
            sep_meas[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    grid, t0 = [], time.time()
    with torch.no_grad():
        reset(m)
        if a.streak == "zero":
            m.veff_frac.zero_()
        if a.neutral_screen:
            m.log_nu_y.zero_(), m.dtr.zero_()
        streak = float(m.veff_fraction())
        for l1 in a.l1:
            for l2 in np.arange(a.l2[0], a.l2[1] + 1e-9, a.l2[2]):
                m.l1_session_deg.fill_(float(l1)), m.l2_session_deg.fill_(float(l2))
                u = m.knobs().double().cpu().numpy()
                tv, sep = [], []
                for s in range(0, B, a.chunk):
                    r = list(range(s, min(s + a.chunk, B)))
                    imgs, _, _, sp = m.forward_full(rows=r, sep_cal_scaled=cal)
                    per = (imgs - t["images"][:, r]).abs().sum(dim=(-2, -1))
                    tv.append(((per * has[:, r]).sum(0) / has[:, r].sum(0).clamp_min(1.0)).cpu())
                    sep.append(((sp * has[:, r]).sum(0) / has[:, r].sum(0).clamp_min(1.0)).cpu())
                grid.append({"l1_session_deg": float(l1), "l2_session_deg": float(l2), "tv": torch.cat(tv).tolist(), "sep_model_um": torch.cat(sep).tolist(),
                             "L1_deg": (lo[i1] + u[:, i1] * (hi[i1] - lo[i1])).tolist(), "L2_deg": (lo[i2] + u[:, i2] * (hi[i2] - lo[i2])).tolist()})
                print(f"L1 {l1:+5.1f} L2 {l2:+5.1f}: image distance {np.mean(grid[-1]['tv']):.3f} ({time.time() - t0:.0f} s)", flush=True)
    pivots = {r["run"]: r.get("pivot_scan_deg", 0.0) for r in runs_of[0]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.tag}.json").write_text(json.dumps({
        "fit": a.fit, "session": a.session, "centres": a.centres, "streak_frac": streak, "n_particles": a.n_particles, "box_L2_deg": [float(lo[i2]), float(hi[i2])],
        "rows": [{**q, "sep_meas_um": float(s), "pivot_scan_deg": pivots[q["run"]]} for q, s in zip(meta, sep_meas)], "grid": grid}))


def parabola_min(x, y):
    k = int(np.argmin(y))
    if 0 < k < len(x) - 1:
        c = np.polyfit(x[k - 1:k + 2], y[k - 1:k + 2], 2)
        if c[0] > 0:
            return float(-c[1] / (2 * c[0]))
    return float(x[k])


def logratio(model, meas):
    ok = np.isfinite(meas) & (meas > 50)
    return float(np.sqrt(np.mean(np.log(np.maximum(model[ok], 5.0) / meas[ok]) ** 2))) if ok.sum() >= 3 else np.nan


def read(a):
    d = json.loads((OUT / f"{a.tag}.json").read_text())
    rows, grid = d["rows"], d["grid"]
    runs = sorted({r["run"] for r in rows})
    L = [f"{a.tag}: fit {d['fit']}, centres {d['centres']}, streak {100 * d['streak_frac']:+.1f} %, {len(rows)} steps; L2 training range {d['box_L2_deg']}",
         "per run: L2 session offset preferred by the images | by the separation at gain 1 (log-ratio rms there) | by the separation with a free gain (shift at the pivot, gain, rms)"]
    res = {}
    for l1 in sorted({g["l1_session_deg"] for g in grid}):
        G = sorted([g for g in grid if g["l1_session_deg"] == l1], key=lambda g: g["l2_session_deg"])
        s = np.array([g["l2_session_deg"] for g in G])
        tv, sep, l2 = (np.array([g[k] for g in G]) for k in ("tv", "sep_model_um", "L2_deg"))     # (grid, rows)
        L += ["", f"L1 session offset {l1:+.1f} deg: mean image distance over all steps " + " ".join(f"{x:+.0f}:{v:.3f}" for x, v in zip(s, tv.mean(1)))]
        out = {}
        for run in runs:
            i = np.array([k for k, r in enumerate(rows) if r["run"] == run])
            meas = np.array([rows[k]["sep_meas_um"] for k in i]); sc = np.array([rows[k]["scan_deg"] for k in i]); piv = rows[i[0]]["pivot_scan_deg"]
            s_img = parabola_min(s, tv[:, i].mean(1))
            c1 = np.array([logratio(sep[g, i], meas) for g in range(len(s))])
            if not np.isfinite(c1).any():
                out[run] = {"image": s_img}
                L.append(f"  {run}: images {s_img:+5.2f} | no measured separation")
                continue
            s_sep = parabola_min(s, c1)
            # the run's separation-against-L2 curve (every step x every grid point), for a free gain about the pivot
            x, y = l2[:, i].ravel(), sep[:, i].ravel()
            o = np.argsort(x); edges = np.arange(x.min(), x.max() + 0.5, 0.5)
            xc = 0.5 * (edges[1:] + edges[:-1]); yc = np.array([np.median(y[(x >= e0) & (x < e1)]) if ((x >= e0) & (x < e1)).any() else np.nan for e0, e1 in zip(edges[:-1], edges[1:])])
            xc, yc = xc[np.isfinite(yc)], yc[np.isfinite(yc)]
            l2_0 = l2[int(np.argmin(np.abs(s))), i]                       # the steps' L2 at session offset 0, gain 1
            l2_piv = l2_0 - (sc - piv)                                    # every step's L2 at the pivot (one value per run)
            best = (np.inf, 0.0, 1.0)
            for g in np.arange(0.4, 1.81, 0.05):
                for sh in np.arange(s.min(), s.max() + 1e-9, 0.25):
                    xx = l2_piv + sh + g * (sc - piv)
                    if xx.min() < xc.min() - 0.3 or xx.max() > xc.max() + 0.3:
                        continue
                    c = logratio(np.interp(xx, xc, yc), meas)
                    if c < best[0]:
                        best = (c, float(sh), float(g))
            out[run] = {"image": s_img, "sep": s_sep, "sep_rms": float(np.nanmin(c1)), "sep_gain": {"shift": best[1], "gain": best[2], "rms": best[0]},
                        "image_distance_at": {f"{x:+.0f}": float(v) for x, v in zip(s, tv[:, i].mean(1))}}
            L.append(f"  {run}: images {s_img:+5.2f} | separation {s_sep:+5.2f} ({np.nanmin(c1):.2f}) | with gain: {best[1]:+5.2f}, gain {best[2]:.2f} ({best[0]:.2f})")
        for k, f in (("image", lambda v: v["image"]), ("sep", lambda v: v.get("sep", np.nan)), ("sep+gain", lambda v: v.get("sep_gain", {}).get("shift", np.nan))):
            v = np.array([f(out[r]) for r in runs]); v = v[np.isfinite(v)]
            L.append(f"  {k:9s} median {np.median(v):+5.2f}, mean {v.mean():+5.2f}, sd {v.std(ddof=1):4.2f}, range {v.min():+5.2f} .. {v.max():+5.2f} deg ({len(v)} runs)")
        gn = np.array([out[r]["sep_gain"]["gain"] for r in runs if "sep_gain" in out[r]])
        L.append(f"  gain      median {np.median(gn):.2f}, mean {gn.mean():.2f}, sd {gn.std(ddof=1):.2f}, range {gn.min():.2f} .. {gn.max():.2f}")
        res[f"{l1:+.1f}"] = out
    (OUT / f"{a.tag}.txt").write_text("\n".join(L) + "\n")
    (OUT / f"{a.tag}_read.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "read"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fit", default="results/stageE/fits/E331_H_long_vb10.json")
    ap.add_argument("--session", choices=["E331", "E300"], default="E331")
    ap.add_argument("--centres", choices=["prior", "box"], default="prior")
    ap.add_argument("--streak", choices=["zero", "fit"], default="zero")
    ap.add_argument("--neutral-screen", action="store_true")
    ap.add_argument("--l1", type=float, nargs="+", default=[-1.5])
    ap.add_argument("--l2", type=float, nargs=3, default=[-8.0, 8.0, 1.0], help="from, to, step [deg]")
    ap.add_argument("--n-particles", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    scan(a) if a.mode == "scan" else read(a)
