"""Which L1 / L2 phases do the two bunches' LENGTHS want, run by run? (E331, energy-feedback-frame surrogate.)

The image distance mixes everything. Three numbers per scan step separate the linac phases much more cleanly:
  separation        energy-gated drive-witness separation of the streaked image [bunch um]
  drive width       time width of the high-energy band of the image [px]
  witness width     the same for the low-energy band
In the surrogate the witness length is almost purely an L1 reading (about -45 % per +1 deg; every other input < 10 %
per prior sigma), the drive length and the separation mostly an L2 reading (docs/stageG_log.md 11-18 04:55).

`map`   per window step of the 12 streaked runs, the surrogate's drive / witness sigma_z and centroid spacing (straight
        from the flow, no image) on a grid of L1 and L2 phase changes about a fit's fitted state.
`read`  per run, the (L1 shift, L2 shift, scan gain) change that best matches the three measured numbers along the scan
        (median absolute log ratio, each over its tolerance), with the fitted gain, a free gain and gain 1.
        --trend adds the witness trend, d log(witness streak width) / d log(separation) along the scan: positive when
        the witness shrinks with the separation (under-compressed), about zero or negative when it is over-compressed.

Measured numbers and the fitted state's own image numbers: the Bmad-probe score.json of that fit (band_xrms_real,
sep_meas_um, band_xrms_cnf_fit, sep_cnf_fit; stageF_score_bmad_probe.py). A changed state's numbers are the fitted
state's, moved by the flow: band width^2 = off^2 + (width_fit^2 - off^2) x (sigma_z / sigma_z_fit)^2, separation =
separation_fit + streak x (spacing - spacing_fit). (Comparing the flow's sigma_z with image widths directly is biased:
the band split and the image window cut the tails.)

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff python scripts/stageG_efb_bunch_features.py \\
      map --fit results/stageE/fits/X.json --tag X
  python scripts/stageG_efb_bunch_features.py read --tag X --score data/<probe>/score.json --streak -0.079
-> results/stageG/anchor/bunch_features_<tag>.{npz,txt,json}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "anchor"
OFF_MODEL_PX = {"witness": 7.5, "drive": 8.8}   # the fitted model's TCAV-off x rms of each band (run 16035: 6.3-9.5 / 8.8-9.0;
                                                # measured 5.2-6.7 / 5.7-7.0)
OFF_MEAS_PX = 5.7                                # measured TCAV-off x rms of the witness band (run 16035: 5.2-6.7)
TOL = {"sep": 0.15, "drive": 0.20, "witness": 0.30, "trend": 0.4}


def do_map(a):
    import torch
    sys.path.insert(0, str(REPO / "scripts"))
    import run_stageE_fit as F
    import stageF_score_bmad_probe as SP
    with torch.no_grad():
        m, _, index, _ = SP.build(a.fit, "fitted", "cuda")
        keys = sorted(index, key=lambda k: index[k])
        keys = [k for k in keys if index[k] < m.base.shape[0]]
        rows = [index[k] for k in keys]
        k0 = m.knobs()[rows].float()
        fl = m.s.flow
        d1 = np.arange(a.l1[0], a.l1[1] + 1e-9, a.l1[2])
        d2 = np.arange(a.l2[0], a.l2[1] + 1e-9, a.l2[2])
        out = np.full((len(rows), len(d1), len(d2), 3), np.nan)
        clipped = 0
        for i1, x1 in enumerate(d1):
            for i2, x2 in enumerate(d2):
                k = k0.clone()
                k[:, m._l1_col] += float(x1) / float(m._l1_span_deg)
                k[:, m._l2_col] += float(x2) / float(m._l2_span_deg)
                bad = ((k[:, [m._l1_col, m._l2_col]] < 0) | (k[:, [m._l1_col, m._l2_col]] > 1)).any(1)
                clipped += int(bad.sum())
                k = k.clamp(0.0, 1.0)
                for lo in range(0, len(rows), a.chunk):
                    kk = k[lo:lo + a.chunk]
                    c = [fl.sample_bunch(kk, j, a.n_particles, z=z[:a.n_particles].to(kk), s=fl.latent_prior_params(kk, j)[0]).double()
                         for j, z in ((0, m.zd), (1, m.zw))]
                    v = torch.stack([c[0][:, :, 2].std(1), c[1][:, :, 2].std(1), c[0][:, :, 2].mean(1) - c[1][:, :, 2].mean(1)], -1)
                    out[lo:lo + a.chunk, i1, i2] = 1e6 * v.cpu().numpy()
                out[bad.cpu().numpy(), i1, i2] = np.nan            # outside the training box
            print(f"L1 {x1:+.1f} done", flush=True)
        gain = (1.0 + m._per_row(m.l2_gain_minus1())[rows]).cpu().numpy()
        scan = m.scan_deg[rows].cpu().numpy() if m.scan_deg is not None else np.zeros(len(rows))
        streak = float(m.veff_fraction())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"bunch_features_{a.tag}.npz", table=out, d1=d1, d2=d2, runs=np.array([k[0] for k in keys]),
             steps=np.array([k[1] for k in keys]), gain=gain, scan=scan, fit=str(a.fit), n_particles=a.n_particles, streak=streak)
    print(f"{len(rows)} steps x {len(d1)} L1 x {len(d2)} L2; {clipped} (step, state) pairs outside the box -> NaN")
    print(f"-> {OUT / f'bunch_features_{a.tag}.npz'}; streak fraction of the fit {streak:+.4f} (read --streak)")


def interp_l2(tab, d2, x):
    """tab (S, n2, 3) along d2, x (S,) -> (S, 3), NaN outside the grid."""
    f = (x - d2[0]) / (d2[1] - d2[0])
    i = np.clip(np.floor(f).astype(int), 0, len(d2) - 2)
    w = f - i
    s = np.arange(tab.shape[0])
    v = tab[s, i] * (1 - w)[:, None] + tab[s, i + 1] * w[:, None]
    v[(f < 0) | (f > len(d2) - 1)] = np.nan
    return v


def trend(width, sep, ok):
    """d log(witness streak width) / d log(separation) along the scan: > 0 when the witness shrinks with the separation."""
    k = ok & np.isfinite(width) & np.isfinite(sep) & (width > 0) & (sep > 20.0)
    if k.sum() < 4:
        return float("nan")
    return float(np.polyfit(np.log(sep[k]), np.log(width[k]), 1)[0])


def do_read(a):
    z = np.load(OUT / f"bunch_features_{a.tag}.npz", allow_pickle=True)
    tab, d1, d2 = z["table"], z["d1"], z["d2"]
    meas = {(r["run"], r["step"]): r for r in json.loads(Path(a.score).read_text())["rows"]}
    st = 1.0 + a.streak
    i0, j0 = int(np.argmin(np.abs(d1))), int(np.argmin(np.abs(d2)))
    lines, res = [], {}
    lines.append(f"{a.tag}: features of the rendered images at the fitted state ({a.score}), moved by the flow's relative "
                 f"sigma_z and spacing changes (streak {a.streak:+.3f}; model unstreaked width {OFF_MODEL_PX['witness']} / "
                 f"{OFF_MODEL_PX['drive']} px); cost = median |log(model / measured)| / tolerance "
                 f"(separation {TOL['sep']}, drive {TOL['drive']}, witness {TOL['witness']}), summed")
    lines.append("run   steps gain, measured witness trend t = d log(witness streak width) / d log(separation) | fitted state: "
                 "cost, model/measured sep, drive, witness, model trend | best, fitted gain: dL1, dL2, cost, ratios | "
                 "best, gain free: dL1, dL2, gain, cost, ratios | best, gain 1: dL1, dL2, cost, ratios"
                 + (f"   (trend in the cost, tolerance {TOL['trend']})" if a.trend else ""))
    shifts = np.arange(d2[0], d2[-1] + 1e-9, 0.25)
    l1_fit = {}
    if a.l1_offset is not None:                            # each run's fitted L1 offset from its DAQ anchor (session + run shift)
        d = json.loads(Path(str(z["fit"])).read_text())
        f = min(d["fits"], key=lambda q: q["final_img_loss"])
        for (k, v), sh in zip(f["per_run"].items(), f["state"][0]["l1_shift_deg"]):
            l1_fit[k.split("/")[1]] = v["l1_session_deg"] + sh
        lines.append(f"L1 held at each run's DAQ anchor {a.l1_offset:+.2f} deg (nearest map row)")
    dgs = np.arange(-0.5, 0.5 + 1e-9, 0.05)
    for run in sorted(set(z["runs"])):
        sel = np.nonzero(z["runs"] == run)[0]
        sel = np.array([i for i in sel if (run, int(z["steps"][i])) in meas])
        if len(sel) < 3:                                   # the TCAV-off run has no streaked steps
            continue
        mr = [meas[(run, int(z["steps"][i]))] for i in sel]
        sep = np.array([r["sep_meas_um"] for r in mr])
        bw = np.array([r["band_xrms_real"] for r in mr], float)
        sep0 = np.array([r["sep_cnf_fit"] for r in mr])
        bw0 = np.array([r["band_xrms_cnf_fit"] for r in mr], float)
        ok_w = np.isfinite(bw[:, 0]) & (bw[:, 0] < 2.0 * np.nanmedian(bw[:, 0])) & np.isfinite(bw0[:, 0])   # band-split failures out
        ok_d = np.isfinite(bw[:, 1]) & (bw[:, 1] > 0.5 * np.nanmedian(bw[:, 1])) & np.isfinite(bw0[:, 1])
        s2 = [np.clip(bw0[:, b] ** 2 - OFF_MODEL_PX[n] ** 2, 1.0, None) for b, n in ((0, "witness"), (1, "drive"))]
        ref = tab[sel, i0, j0]
        tr_meas = trend(np.sqrt(np.clip(bw[:, 0] ** 2 - OFF_MEAS_PX ** 2, 1.0, None)), sep, ok_w)
        g, sc = float(np.median(z["gain"][sel])), z["scan"][sel]

        def cost(i1, shift, dg):
            v = interp_l2(tab[sel, i1], d2, shift + dg * sc)
            if np.isnan(v).mean() > 0.2:
                return np.inf, None
            r_s = np.log((sep0 + (v[:, 2] - ref[:, 2]) * st) / sep)
            r_d = np.log(np.sqrt(OFF_MODEL_PX["drive"] ** 2 + s2[1] * (v[:, 0] / ref[:, 0]) ** 2) / bw[:, 1])[ok_d]
            r_w = np.log(np.sqrt(OFF_MODEL_PX["witness"] ** 2 + s2[0] * (v[:, 1] / ref[:, 1]) ** 2) / bw[:, 0])[ok_w]
            c = np.nanmedian(np.abs(r_s)) / TOL["sep"] + np.nanmedian(np.abs(r_d)) / TOL["drive"] + np.nanmedian(np.abs(r_w)) / TOL["witness"]
            tr = trend(np.sqrt(s2[0]) * v[:, 1] / ref[:, 1], sep0 + (v[:, 2] - ref[:, 2]) * st, ok_w)
            if a.trend:
                c = c + abs(tr - tr_meas) / TOL["trend"]
            return float(c), [float(np.exp(np.nanmedian(q))) for q in (r_s, r_d, r_w)] + [tr]

        c0, q0 = cost(i0, 0.0, 0.0)
        l1_grid = range(len(d1))
        if a.l1_offset is not None:                        # L1 held at the run's DAQ anchor + l1_offset
            l1_grid = [int(np.argmin(np.abs(d1 - (a.l1_offset - l1_fit[run]))))]
        best = {}
        for name, grid in (("fitted gain", [0.0]), ("gain free", dgs), ("gain 1", [1.0 - g])):
            b = (np.inf, 0.0, 0.0, g, None)
            for i1 in l1_grid:
                for dg in grid:
                    if not 0.4 <= g + dg <= 1.6:
                        continue
                    for s in shifts:
                        c, q = cost(i1, s, dg)
                        if c < b[0]:
                            b = (c, float(d1[i1]), float(s), float(g + dg), q)
            best[name] = b
        res[run] = {"steps": int(len(sel)), "fitted_gain": g, "trend_measured": tr_meas, "fitted": {"cost": c0, "ratios": q0},
                    "l1_fit_offset": l1_fit.get(run),
                    **{k: {"cost": v[0], "dL1": v[1], "dL2": v[2], "gain": v[3], "ratios": v[4]} for k, v in best.items()}}
        fmt = lambda q: (" ".join(f"{x:.2f}" for x in q[:3]) + f" t{q[3]:+.2f}") if q else "-"
        b1, b2, b3 = best["fitted gain"], best["gain free"], best["gain 1"]
        lines.append(f"{run} {len(sel):3d} {g:.2f} t{tr_meas:+.2f} | {c0:5.2f}  {fmt(q0)} | {b1[1]:+.1f} {b1[2]:+.2f}  {b1[0]:5.2f}  {fmt(b1[4])} | "
                     f"{b2[1]:+.1f} {b2[2]:+.2f} {b2[3]:.2f}  {b2[0]:5.2f}  {fmt(b2[4])} | {b3[1]:+.1f} {b3[2]:+.2f}  {b3[0]:5.2f}  {fmt(b3[4])}")
    txt = "\n".join(lines)
    print(txt)
    sfx = ("_trend" if a.trend else "") + (f"_l1{a.l1_offset:+.1f}" if a.l1_offset is not None else "")
    (OUT / f"bunch_features_{a.tag}{sfx}.txt").write_text(txt + "\n")
    (OUT / f"bunch_features_{a.tag}{sfx}.json").write_text(json.dumps({"tag": a.tag, "streak": a.streak, "trend": a.trend, "runs": res}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("map")
    p.add_argument("--fit", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--l1", type=float, nargs=3, default=(-3.0, 3.0, 0.5))
    p.add_argument("--l2", type=float, nargs=3, default=(-6.0, 6.0, 0.5))
    p.add_argument("--n-particles", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=128)
    p = sub.add_parser("read")
    p.add_argument("--tag", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--streak", type=float, default=0.0, help="streak fraction of the fit (spacing changes x (1 + streak))")
    p.add_argument("--trend", action="store_true", help="add the witness trend along the scan to the cost (-> ..._trend.txt)")
    p.add_argument("--l1-offset", type=float, default=None,
                   help="hold each run's L1 at its DAQ anchor + this [deg] and search the L2 shift and gain only")
    a = ap.parse_args()
    do_map(a) if a.mode == "map" else do_read(a)


if __name__ == "__main__":
    main()
