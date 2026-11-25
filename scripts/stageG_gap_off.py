"""Is the bend of x along the bunch in the measured beam? The unstreaked (TCAV-off) screen image shows x against energy,
and energy follows z inside each bunch, so a bend of x along z shows there as x moving with the energy row. Per probe
row three TCAV-off images WITHOUT the row correction, through the fit's screen path:

  measured   the step's TCAV-off average (targets variant 'none': scripts/build_targets_variants.py --variant none).
             E300: the row's own step. E331: only run 16035 has TCAV-off shots; rows of the runs at its L1 / laser
             setpoint (16021, 16022) take the 16035 step at the same scan distance from the BC14 centre (the matching
             of the row reference, Ryan 11-03); the other E331 runs have no measured image
  Bmad       Bmad's XTCAVF beam of the row, TCAV off
  surrogate  the fit's own beam of the row, TCAV off

Each image's x centre per energy row comes from the deployed row fits (fit._row_job, the routine behind the row
correction). Per image: the rms of that centre over the rows (charge-weighted, "bend"), its straight-line change across
the beam's energy extent ("shear"), the x rms of the image as it is and with the rows centred. Per pair: the rms
difference of the two centre curves. All in screen um; bunch um = screen um / streak calibration. Nothing is fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_off.py PROBE [EVERY]
-> results/stageG/gap/off_<probe>.json, off_<probe>.npz (images and curves), results/stageG/figures/gap_off_<probe>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402
from xtcav_gpsr_tuning.fit import _row_job, shift_rows  # noqa: E402

OUT = REPO / "results" / "stageG" / "gap"
NONE = {"15668": "results/stageD3/15668/targets_rowref_none_streak0.6.npz", "15671": "results/stageD3/15671/targets_rowref_none_streak0.6.npz",
        "15673": "results/stageD2/15673/targets_rowref_none_streak0.6.npz", "16035": "results/stageE/16035/targets_rowref_none_streak0.6.npz"}
E331_MATCHED, MATCH_TOL_DEG = ("16021", "16022"), 0.5
PX_UM = 30.5


def measured_off(run):
    """{step: raw TCAV-off image in the model's orientation (rows flipped, as orient_targets does)}, scan values.
    step = position in the file, counted from 0 as the fit and the probes count (the file's own 'steps' labels start at 1)."""
    z = np.load(REPO / NONE[run])
    ok = z["n_off"] > 0
    return {i: z["off_images"][i][::-1].copy() for i in range(len(ok)) if ok[i]}, {i: float(v) for i, v in enumerate(z["scan_vals_deg"])}


def raw_off(m, beam, qd, qw):
    nd0, m.n = m.n, qd.shape[1]
    try:
        raw = m._render(beam, qd, qw, 0.0, m.phi * 360.0, m._frame_xy0(beam, qd, qw))
    finally:
        m.n = nd0
    return m._anchor(m._blur(raw, 0.0))[0].double().cpu().numpy()


def curve(im):
    """(centre per row [px], NaN where no fit; row weights; stats)"""
    im = np.clip(im, 0, None)
    im = im / im.sum()
    d, _, sh = _row_job(im)
    w = im.sum(1)
    ok = np.isfinite(d) & (w > 0)
    x = np.arange(im.shape[1])
    xr = lambda a: float(np.sqrt((a.sum(0) * (x - (a.sum(0) * x).sum() / a.sum()) ** 2).sum() / a.sum()) * PX_UM)
    st = {"xrms_raw": xr(im), "xrms_centred": float("nan"), "bend_rms": float("nan"), "shear": float("nan")}
    if ok.sum() >= 5:
        r, dd, ww = np.arange(len(d))[ok], d[ok], w[ok] / w[ok].sum()
        mu, rm = (ww * dd).sum(), (ww * r).sum()
        slope = (ww * (r - rm) * (dd - mu)).sum() / (ww * (r - rm) ** 2).sum()
        cw = np.cumsum(w) / w.sum()
        ext = np.searchsorted(cw, 0.95) - np.searchsorted(cw, 0.05)
        st["bend_rms"] = float(np.sqrt((ww * (dd - mu) ** 2).sum()) * PX_UM)
        st["shear"] = float(slope * ext * PX_UM)
        if sh is not None:
            c = shift_rows(torch.as_tensor(im), torch.as_tensor(np.where(np.isfinite(sh), sh, 0.0))).numpy()
            st["xrms_centred"] = xr(c)
    return d, w, st


def curve_diff(da, wa, db, wb):
    ok = np.isfinite(da) & np.isfinite(db)
    if ok.sum() < 5:
        return float("nan")
    w = np.minimum(wa, wb)[ok]
    w = w / w.sum()
    e = (da - db)[ok]
    return float(np.sqrt((w * (e - (w * e).sum()) ** 2).sum()) * PX_UM)


@torch.no_grad()
def main():
    name = sys.argv[1]
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    cal = float(S.sep_cal(m))
    fit = json.loads((REPO / pt["fit"]).read_text())
    pr = min(fit["fits"], key=lambda q: q["final_img_loss"])["per_run"]
    pivot = {k.split("/")[1]: v.get("pivot_scan_deg", 0.0) for k, v in pr.items()}
    e331 = m.session == "E331"
    meas = {r: measured_off(r) for r in (("16035",) if e331 else ("15668", "15671", "15673")) if (REPO / NONE[r]).exists()}
    rows = [r for r in probe["rows"] if r["point"] == "fit"][::every]
    out, keep = [], {"meas": [], "bmad": [], "surr": [], "d_meas": [], "d_bmad": [], "d_surr": []}
    for r in rows:
        i = pos[(r["run"], r["step"])]
        bs, qd, qw = m._beam(m.knobs()[[i]], [i])
        bb, qdb, qwb, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
        ims = {"surr": raw_off(m, bs, qd, qw), "bmad": raw_off(m, bb, qdb, qwb)}
        if e331 and r["run"] in E331_MATCHED and "16035" in meas:
            im35, sc35 = meas["16035"]
            dist = r["scan_deg"] - pivot[r["run"]]
            s = min(im35, key=lambda q: abs((sc35[q] - pivot["16035"]) - dist))
            if abs((sc35[s] - pivot["16035"]) - dist) <= MATCH_TOL_DEG:
                ims["meas"] = im35[s]
        elif not e331 and r["run"] in meas and int(r["step"]) in meas[r["run"]][0]:
            ims["meas"] = meas[r["run"]][0][int(r["step"])]
        rec = {"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"])}
        cv = {}
        for k, im in ims.items():
            d, w, st = curve(im)
            cv[k] = (d, w)
            rec.update({f"{k}_{a}": b for a, b in st.items()})
        for a, b in (("meas", "bmad"), ("meas", "surr"), ("bmad", "surr")):
            if a in cv and b in cv:
                rec[f"diff_{a}_{b}"] = curve_diff(*cv[a], *cv[b])
        out.append(rec)
        if "meas" in ims:
            for k in ("meas", "bmad", "surr"):
                keep[k].append(ims[k].astype(np.float32))
                keep["d_" + k].append(cv[k][0])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"off_{name}.json").write_text(json.dumps({"cal": cal, "rows": out}))
    if keep["meas"]:
        np.savez_compressed(OUT / f"off_{name}.npz", **{k: np.stack(v) for k, v in keep.items()})

    def med(k, R):
        v = np.array([o[k] for o in R if k in o and np.isfinite(o[k])])
        return float(np.median(v)) if v.size else float("nan")

    wm = [o for o in out if "meas_bend_rms" in o]
    print(f"== {name}: {len(out)} rows, {len(wm)} with a measured TCAV-off image; streak calibration {cal:.2f} (screen um per bunch um)")
    for lab, R in (("rows with a measured image", wm), ("all rows", out)):
        if not R:
            continue
        print(f"   {lab} ({len(R)}), screen um:")
        for k, what in (("bend_rms", "x centre over the energy rows, rms"), ("shear", "x centre, straight-line change across the beam"),
                        ("xrms_raw", "x rms of the image as it is"), ("xrms_centred", "x rms with the rows centred")):
            print(f"      {what:48s} measured {med('meas_' + k, R):7.1f} | Bmad {med('bmad_' + k, R):7.1f} | surrogate {med('surr_' + k, R):7.1f}")
        print(f"      rms difference of the x-centre curves: measured-Bmad {med('diff_meas_bmad', R):.1f} | measured-surrogate {med('diff_meas_surr', R):.1f} | Bmad-surrogate {med('diff_bmad_surr', R):.1f}")
    if keep["meas"]:
        n = min(6, len(keep["meas"]))
        pick = [int(round(q)) for q in np.linspace(0, len(keep["meas"]) - 1, n)]
        recs = [o for o in out if "meas_bend_rms" in o]
        fig, ax = plt.subplots(3, n, figsize=(3.0 * n, 6.6), squeeze=False)
        for j, k in enumerate(pick):
            for a, (key, lab) in zip(ax[:, j], (("meas", "measured"), ("bmad", "Bmad"), ("surr", "surrogate"))):
                im = keep[key][k]
                a.imshow(im, aspect="auto", cmap="viridis", origin="upper")
                d = keep["d_" + key][k]
                rr = np.arange(len(d))
                okd = np.isfinite(d)
                col = (im.sum(0) * np.arange(im.shape[1])).sum() / im.sum()
                a.plot(col + d[okd] - np.nanmean(d), rr[okd], color="white", lw=0.8)
                a.set_xticks([]); a.set_yticks([])
                if j == 0:
                    a.set_ylabel(lab, fontsize=9)
            ax[0, j].set_title(f"{recs[k]['run']} step {recs[k]['step']} ({recs[k]['scan_deg']:+.2f} deg)", fontsize=8)
        fig.suptitle(f"{name}: TCAV-off images without the row correction (x horizontal, energy vertical); white: fitted x centre per energy row", fontsize=10)
        fig.tight_layout()
        path = REPO / "results/stageG/figures" / f"gap_off_{name}.png"
        fig.savefig(path, dpi=110)
        print("->", path)


if __name__ == "__main__":
    main()
