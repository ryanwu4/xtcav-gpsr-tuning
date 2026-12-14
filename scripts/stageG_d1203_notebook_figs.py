"""Figures for the notebook entry on the 12-03 fit with the energy-budget L2 (option A) and tonight's slice-BPM block
(12-04). Reads results/stageG/d1203/figdata/ (stageG_d1203_figdata.py, stageG_d1203_bmad_images.py), the fits, the
Bmad scores, the slice-BPM response files and the runtime tool's simulated test.

  (fit env) python scripts/stageG_d1203_notebook_figs.py [names...]
-> lab-notebook/images/2026-12-04_d1203_<name>.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FD = REPO / "results/stageG/d1203/figdata"
OUT = REPO.parent / "lab-notebook/images"
PREFIX = "2026-12-04_d1203_"

A_COL, P_COL, C3 = "#257de0", "#f47230", "#00b894"     # option A, PDES-based fit, third series
INK, INK2, GRID = "#191919", "#666666", "#dddddd"
RES = LinearSegmentedColormap.from_list("res", ["#1f5fae", "#257de0", "#f0f0f0", "#ec4647", "#b3262a"])
IMG = "Greys"
SIGN = ["XTCAV −90°", "XTCAV +90°"]                     # fit slot 0 / 1 (rows flipped, signs swapped from the camera)
CAL = {0: 14.04, 1: 12.84}                             # screen um per bunch um: slot 0 = camera -90, slot 1 = +90
ETA_M, E_GEV = 0.0549, 10.0                            # measured dispersion at DTOTR2, beam energy
CROP = (slice(25, 145), slice(10, 295))                # rows (energy), cols (time) holding the beam

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- data
def load(tag, cfg):
    d = dict(np.load(FD / f"{tag}_{cfg}.npz"))
    d["t_h"] = np.array([int(n[5:7]) + int(n[7:9]) / 60 + int(n[9:11]) / 3600 for n in d["name"]])
    d["tv"] = np.abs(d["model"] - d["meas"]).sum((-2, -1))           # (2, B)
    d["tv_off"] = np.abs(d["model_off"] - d["meas_off"]).sum((-2, -1))
    return d


SEL = json.loads((REPO / "results/stageG/d1203/selection_eb.json").read_text())
BLOCKS = [b["run"] for b in SEL]
HELD = [b["run"] for b in SEL if b["heldout"]]
T0 = {b["run"]: int(b["t_start"][:2]) + int(b["t_start"][3:]) / 60 for b in SEL}


def shade_heldout(ax, label=True):
    for i, r in enumerate(HELD):
        ax.axvspan(T0[r], T0[r] + 0.5, color="#eeeeee", zorder=0, label="held-out block" if (label and i == 0) else None)


def hours_axis(ax):
    ax.set_xlim(13.9, 23.1)
    ax.set_xticks(range(14, 24))
    ax.set_xticklabels([f"{h}:00" for h in range(14, 24)])


def save(fig, name):
    p = OUT / f"{PREFIX}{name}.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    print(p)


def both(tag, kind):
    """All 127 steps: fitted blocks + held-out blocks. kind 'fit' = offsets as fitted / interpolated for held-out,
    'pv' = block offsets at zero everywhere."""
    a = load(tag, "fitted" if kind == "fit" else "fitted0")
    b = load(tag, "heldoutI" if kind == "fit" else "heldout0")
    out = {}
    for k in ("model", "meas", "model_off", "meas_off", "tv"):
        out[k] = np.concatenate([a[k], b[k]], axis=1 if k in ("model", "meas", "tv") else 0)
    for k in ("run", "step", "name", "scan_deg", "t_h", "tv_off"):
        out[k] = np.concatenate([a[k], b[k]])
    out["held"] = np.r_[np.zeros(len(a["run"]), bool), np.ones(len(b["run"]), bool)]
    return out


# ----------------------------------------------------------------------------- image helpers
def show(ax, img, vmax, title=None):
    ax.imshow(img[CROP], origin="lower", cmap=IMG, norm=PowerNorm(0.5, 0, vmax), aspect="equal", interpolation="none")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK)


def resid(ax, d, vlim, title=None):
    ax.imshow(d[CROP], origin="lower", cmap=RES, vmin=-vlim, vmax=vlim, aspect="equal", interpolation="none")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK)


def scalebars(ax, slot=0):
    """100 um along the bunch (horizontal) and 100 MeV (vertical) in the cropped frame."""
    px_t = 100.0 * CAL[slot] * 1e-6 / 3.05e-5
    px_e = 0.1 / E_GEV * ETA_M / 3.05e-5
    x0, y0 = 6, 14
    ax.plot([x0, x0 + px_t], [y0, y0], color=INK, lw=1.5)
    ax.plot([x0, x0], [y0, y0 + px_e], color=INK, lw=1.5)
    ax.text(x0 + px_t / 2, y0 - 3, "100 µm", fontsize=6, ha="center", va="top", color=INK)
    ax.text(x0 + 4, y0 + px_e, "100 MeV", fontsize=6, ha="left", va="center", color=INK)


def gallery(rows, name, suptitle, colhead=True):
    """rows: list of (label, meas (2,ny,nx), model (2,ny,nx), meas_off, model_off). 9 columns: per image type
    measured / model / model - measured."""
    n = len(rows)
    fig, ax = plt.subplots(n, 9, figsize=(17, 1.02 * n + 0.9), gridspec_kw={"wspace": 0.03, "hspace": 0.38})
    ax = np.atleast_2d(ax)
    for i, (lab, me, mo, meo, moo) in enumerate(rows):
        trip = [(me[0], mo[0], SIGN[0]), (me[1], mo[1], SIGN[1]), (meo, moo, "XTCAV off")]
        vl = max(np.percentile(np.abs(b - a), 99.7) for a, b, _ in trip)
        for j, (a, b, nm) in enumerate(trip):
            vm = max(a.max(), b.max())
            tv = float(np.abs(b - a).sum())
            show(ax[i, 3 * j], a, vm, f"{nm}: measured" if (colhead and i == 0) else None)
            show(ax[i, 3 * j + 1], b, vm, "model" if (colhead and i == 0) else None)
            resid(ax[i, 3 * j + 2], b - a, vl, "model − measured" if (colhead and i == 0) else None)
            ax[i, 3 * j + 2].set_xlabel(f"distance {tv:.2f}", fontsize=7, labelpad=1, color=INK)
        ax[i, 0].text(-0.04, 0.5, lab, transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=8, color=INK)
    scalebars(ax[-1, 0], 0)
    fig.suptitle(suptitle, fontsize=10, color=INK, x=0.5, y=0.995 if n > 3 else 1.02)
    save(fig, name)


# ----------------------------------------------------------------------------- figures
def fig_drift():
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"hspace": 0.12})
    t, old, new = [], [], []
    for b in SEL:
        mc = json.loads(Path(b["machine_config"]).read_text())
        for s, po, pn in zip(b["steps"], mc["L2_pdes_scan_vals_deg"], mc["L2_scan_vals_deg"]):
            n = s["name"]
            t.append(int(n[5:7]) + int(n[7:9]) / 60 + int(n[9:11]) / 3600), old.append(po), new.append(pn)
    shade_heldout(ax[0])
    ax[0].plot(t, old, "o", ms=3.5, color=P_COL, label="old input: L2 PDES + 45°")
    ax[0].plot(t, new, "o", ms=3.5, color=A_COL, label="new input: beam phase from the BC14 energy budget (centred)")
    ax[0].set_ylabel("L2 scan value [deg]")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title("What each fit is told about L2, step by step", fontsize=10, loc="left")
    shade_heldout(ax[1], label=False)
    for tag, col, lab in (("D1203_H_prior", P_COL, "fit on PDES"), ("D1203_E_prior", A_COL, "fit on the energy budget")):
        d = np.load(FD / f"{tag}_fitted.npz")
        tb = [T0[r] + 0.25 for r in BLOCKS if r not in HELD]
        ax[1].plot(tb, d["l2_shift_deg"], "-o", ms=5, lw=1.5, color=col, label=lab)
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_ylabel("fitted L2 block offset [deg]")
    ax[1].legend(loc="lower left", fontsize=8)
    ax[1].set_title("What each fit still had to add per 30-min block (the drift its input missed)", fontsize=10, loc="left")
    hours_axis(ax[1])
    ax[1].set_xlabel("time on 12-03")
    save(fig, "drift")


def fig_blocks():
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"hspace": 0.18})
    for k, (kind, title) in enumerate((("pv", "Forecast from PVs only (every block offset at zero)"),
                                      ("fit", "With block offsets (fitted; held-out blocks: interpolated from neighbours)"))):
        shade_heldout(ax[k], label=(k == 0))
        for tag, col, lab, dx in (("D1203_H_prior", P_COL, "fit on PDES", -0.04), ("D1203_E_prior", A_COL, "fit on the energy budget", 0.04)):
            d = both(tag, kind)
            tvs = d["tv"].mean(0)
            x = [T0[r] + 0.25 + dx for r in BLOCKS]
            m = [tvs[d["run"] == r].mean() for r in BLOCKS]
            lo = [np.percentile(tvs[d["run"] == r], 16) for r in BLOCKS]
            hi = [np.percentile(tvs[d["run"] == r], 84) for r in BLOCKS]
            ax[k].vlines(x, lo, hi, color=col, lw=1.2, alpha=0.7)
            ax[k].plot(x, m, "o", ms=6, color=col, label=f"{lab}: mean {tvs.mean():.3f} (held out {tvs[d['held']].mean():.3f})",
                       markeredgecolor="white", markeredgewidth=0.8)
        ax[k].set_ylabel("image distance (streaked)")
        ax[k].set_ylim(0.12, 1.62)
        ax[k].legend(loc="lower left", fontsize=8)
        ax[k].set_title(title, fontsize=10, loc="left")
    hours_axis(ax[1])
    ax[1].set_xlabel("block start on 12-03 (dot: block mean; bar: 16–84 % of its steps)")
    save(fig, "blocks")


def fig_steps():
    d = both("D1203_E_prior", "fit")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    shade_heldout(ax)
    for v, col, lab in ((d["tv"][0], A_COL, SIGN[0]), (d["tv"][1], P_COL, SIGN[1]), (d["tv_off"], C3, "XTCAV off")):
        ax.plot(d["t_h"], v, "o", ms=3.5, color=col, label=f"{lab} (mean {v.mean():.2f})")
    ax.set_ylabel("image distance")
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    hours_axis(ax)
    ax.set_ylim(0.2, 1.3)
    ax.set_xlabel("time on 12-03 (fit on the energy budget; fitted blocks as fitted, held-out blocks with interpolated offsets)")
    save(fig, "steps")


def pick(d, run, step):
    return int(np.nonzero((d["run"] == run) & (d["step"] == step))[0][0])


def fmt_t(name):
    return f"{name[5:7]}:{name[7:9]}:{name[9:11]}"


def fig_gallery_day():
    d = load("D1203_E_prior", "fitted")
    picks = []
    for r in ("B01", "B04", "B08", "B10", "B14", "B16"):
        ix = np.nonzero(d["run"] == r)[0]
        if r == "B10":
            i = pick(d, "B10", 2)
        else:
            tv = d["tv"].mean(0)[ix]
            i = ix[np.argsort(tv)[len(tv) // 2]]                     # the block's median step
        picks.append(i)
    rows = [(f"{fmt_t(d['name'][i])}\nmean {d['tv'].mean(0)[i]:.2f}" + ("\ntonight's\nbase row" if d["run"][i] == "B10" else ""),
             d["meas"][:, i], d["model"][:, i], d["meas_off"][i], d["model_off"][i]) for i in picks]
    gallery(rows, "gallery_day", "Measured and model images across 12-03 (fit on the energy budget, as fitted; the median step of six of the twelve fitted blocks, and tonight's base step)")


def fig_gallery_extremes():
    d = load("D1203_E_prior", "fitted")
    tv = d["tv"].mean(0)
    o = np.argsort(tv)
    picks = list(o[:3]) + list(o[-3:])
    rows = [(("best " if k < 3 else "worst ") + f"{fmt_t(d['name'][i])}\nmean {tv[i]:.2f}", d["meas"][:, i], d["model"][:, i],
             d["meas_off"][i], d["model_off"][i]) for k, i in enumerate(picks)]
    gallery(rows, "gallery_extremes", "The three best and three worst fitted steps (fit on the energy budget)")


def fig_gallery_heldout():
    p, e = load("D1203_H_prior", "heldout0"), load("D1203_E_prior", "heldout0")
    fig, ax = plt.subplots(4, 7, figsize=(14, 4.9), gridspec_kw={"wspace": 0.03, "hspace": 0.3})
    for i, r in enumerate(HELD):
        ix = np.nonzero(e["run"] == r)[0]
        k = ix[np.argsort(e["tv"].mean(0)[ix])[len(ix) // 2]]
        assert p["name"][k] == e["name"][k]
        me = e["meas"][:, k]
        vm = me[0].max()
        vl = max(np.percentile(np.abs(q["model"][0, k] - me[0]), 99.7) for q in (p, e))
        show(ax[i, 0], me[0], vm, "measured" if i == 0 else None)
        show(ax[i, 1], p["model"][0, k], vm, "fit on PDES" if i == 0 else None)
        resid(ax[i, 2], p["model"][0, k] - me[0], vl, "PDES − measured" if i == 0 else None)
        show(ax[i, 3], e["model"][0, k], vm, "fit on energy budget" if i == 0 else None)
        resid(ax[i, 4], e["model"][0, k] - me[0], vl, "energy budget − measured" if i == 0 else None)
        for j, q in ((2, p), (4, e)):
            ax[i, j].set_xlabel(f"distance {np.abs(q['model'][0, k] - me[0]).sum():.2f}", fontsize=7, labelpad=1)
        show(ax[i, 5], e["meas"][1, k], e["meas"][1, k].max(), f"measured {SIGN[1]}" if i == 0 else None)
        show(ax[i, 6], e["model"][1, k], e["meas"][1, k].max(), "energy budget" if i == 0 else None)
        ax[i, 0].text(-0.04, 0.5, f"held out\n{fmt_t(e['name'][k])}", transform=ax[i, 0].transAxes, ha="right",
                      va="center", fontsize=8)
    scalebars(ax[-1, 0], 0)
    fig.suptitle(f"Held-out blocks forecast from PVs only (block offsets at zero); {SIGN[0]} unless marked", fontsize=10, y=1.0)
    save(fig, "gallery_heldout")


def fig_mean_resid():
    d = load("D1203_E_prior", "fitted")
    eve = d["t_h"] >= 19.0
    fig, ax = plt.subplots(3, 3, figsize=(12, 4.6), gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    types = [(d["meas"][0], d["model"][0], SIGN[0]), (d["meas"][1], d["model"][1], SIGN[1]),
             (d["meas_off"], d["model_off"], "XTCAV off")]
    for j, (me, mo, nm) in enumerate(types):
        show(ax[0, j], me.mean(0), me.mean(0).max(), f"{nm}: mean measured image")
        r1, r2 = (mo - me)[~eve].mean(0), (mo - me)[eve].mean(0)
        vl = max(np.percentile(np.abs(r1), 99.8), np.percentile(np.abs(r2), 99.8))
        resid(ax[1, j], r1, vl, "mean model − measured, 14:00–18:30")
        resid(ax[2, j], r2, vl, "mean model − measured, 19:00–22:30")
    scalebars(ax[0, 0], 0)
    fig.suptitle("Where the model is wrong on average (fit on the energy budget, 103 fitted steps; red = model too bright)",
                 fontsize=10, y=1.01)
    save(fig, "mean_resid")


def fig_projections():
    d = load("D1203_E_prior", "fitted")
    picks = [pick(d, r, s) for r, s in (("B01", 4), ("B05", 4), ("B10", 2), ("B15", 4))]
    fig, ax = plt.subplots(len(picks), 3, figsize=(11, 2.0 * len(picks)), gridspec_kw={"hspace": 0.45, "wspace": 0.2})
    bt = [3.05e-5 / (CAL[s] * 1e-6) for s in (0, 1)]               # bunch um per pixel
    me_px = 3.05e-5 / ETA_M * E_GEV * 1e3                            # MeV per pixel
    for i, k in enumerate(picks):
        for j, (me, mo, nm, x, xl) in enumerate((
                (d["meas"][0, k].sum(0), d["model"][0, k].sum(0), f"{SIGN[0]}: current profile", np.arange(300) * bt[0], "position along the bunch [µm]"),
                (d["meas"][1, k].sum(0), d["model"][1, k].sum(0), f"{SIGN[1]}: current profile", np.arange(300) * bt[1], "position along the bunch [µm]"),
                (d["meas_off"][k].sum(1), d["model_off"][k].sum(1), "XTCAV off: energy spectrum", np.arange(160) * me_px, "energy [MeV, arbitrary zero]"))):
            a = ax[i, j]
            a.fill_between(x, me, color="#cccccc", label="measured", step="mid")
            a.plot(x, mo, color=A_COL, lw=1.5, label="model", drawstyle="steps-mid")
            nz = np.nonzero((me + mo) > 1e-4)[0]
            a.set_xlim(x[max(nz[0] - 5, 0)], x[min(nz[-1] + 5, len(x) - 1)])
            a.set_yticks([])
            if i == 0:
                a.set_title(nm, fontsize=9)
            if i == len(picks) - 1:
                a.set_xlabel(xl)
            if j == 0:
                a.set_ylabel(f"{fmt_t(d['name'][k])}", rotation=0, ha="right", va="center")
        if i == 0:
            ax[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Projections: measured (grey) and model (blue), fit on the energy budget", fontsize=10, y=1.0)
    save(fig, "projections")


def fig_scan():
    d = both("D1203_E_prior", "fit")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.25})
    cm = plt.get_cmap("Blues")
    rel = d["scan_deg"] - np.array([np.median(d["scan_deg"][d["run"] == r]) for r in d["run"]])
    sc = ax[0].scatter(rel, d["tv"].mean(0), c=d["t_h"], cmap=cm, vmin=12, vmax=23, s=16, edgecolors="none")
    ax[0].set_xlabel("L2 scan value minus its block's median [deg]")
    ax[0].set_ylabel("image distance (streaked, mean of signs)")
    cb = fig.colorbar(sc, ax=ax[0], pad=0.01)
    cb.set_label("time of day [h]")
    ax[1].plot(d["tv"][0], d["tv"][1], "o", ms=3.5, color=A_COL)
    lim = [0.25, 1.25]
    ax[1].plot(lim, lim, color=INK2, lw=0.8)
    ax[1].set_xlim(lim), ax[1].set_ylim(lim)
    ax[1].set_xlabel(f"image distance, {SIGN[0]}")
    ax[1].set_ylabel(f"image distance, {SIGN[1]}")
    ax[1].set_title(f"{(d['tv'][1] > d['tv'][0]).mean() * 100:.0f} % of steps fit {SIGN[0]} better", fontsize=9)
    save(fig, "scan_sign")


def bmad_rows(probe):
    s = json.loads((REPO / "data" / probe / "score.json").read_text())
    return s["rows"]


def fig_bmad():
    A = {(r["run"], r["step"]): r for r in bmad_rows("s2e_efb_probe_D1203_E")}
    P = {(r["run"], r["step"]): r for r in bmad_rows("s2e_efb_probe_D1203_fits") if r["point"] == "prior"}
    keys = [k for k in A if k in P]
    a = np.array([A[k]["tv_bmad_fit"] for k in keys])
    p = np.array([P[k]["tv_bmad_fit"] for k in keys])
    s = np.array([A[k]["tv_cnf_fit"] for k in keys])
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.5, 1]})
    lim = [0.35, 1.25]
    ax[0].plot(p, a, "o", ms=4, color=A_COL)
    ax[0].plot(lim, lim, color=INK2, lw=0.8)
    ax[0].set_xlim(lim), ax[0].set_ylim(lim)
    ax[0].set_xlabel("Bmad image distance, fit on PDES")
    ax[0].set_ylabel("Bmad image distance, fit on energy budget")
    ax[0].set_title(f"below the line: energy budget better ({(a < p).mean() * 100:.0f} % of rows)", fontsize=9)
    rng = np.random.default_rng(0)
    fitted = [r for r in BLOCKS if r not in HELD]
    for i, r in enumerate(fitted):
        dd = np.array([A[k]["tv_bmad_fit"] - P[k]["tv_bmad_fit"] for k in keys if k[0] == r])
        bs = [np.median(rng.choice(dd, len(dd))) for _ in range(2000)]
        x = T0[r] + 0.25
        ax[1].vlines(x, *np.percentile(bs, [16, 84]), color=A_COL, lw=2)
        ax[1].plot(x, np.median(dd), "o", ms=6, color=A_COL, markeredgecolor="white")
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_ylabel("Bmad: energy budget − PDES (median per block)")
    hours_axis(ax[1])
    ax[1].set_xlabel("block start on 12-03 (bar: 16–84 % bootstrap)")
    ax[1].set_title("below zero: the energy-budget state is closer to the measurement", fontsize=9)
    ax[2].plot(s, a, "o", ms=4, color=A_COL)
    ax[2].plot(lim, lim, color=INK2, lw=0.8)
    ax[2].set_xlim(lim), ax[2].set_ylim(lim)
    ax[2].set_xlabel("surrogate image distance")
    ax[2].set_ylabel("Bmad image distance")
    ax[2].set_title(f"same state, same rows: Bmad median {np.median(a):.3f}, surrogate {np.median(s):.3f}", fontsize=9)
    save(fig, "bmad_scores")


def fig_bmad_gallery():
    e = dict(np.load(FD / "bmad_s2e_efb_probe_D1203_E_E.npz"))
    p = dict(np.load(FD / "bmad_s2e_efb_probe_D1203_fits_prior.npz"))
    want = [("B04", 4), ("B10", 2), ("B14", 4), ("B15", 4)]
    fig, ax = plt.subplots(len(want), 7, figsize=(15, 1.3 * len(want) + 0.6), gridspec_kw={"wspace": 0.03, "hspace": 0.4})
    for i, (r, st) in enumerate(want):
        k = int(np.nonzero((e["run"] == r) & (e["step"] == st))[0][0])
        kp = int(np.nonzero((p["run"] == r) & (p["step"] == st))[0][0])
        me = e["meas"][k, 0]
        vm = me.max()
        cols = [(e["cnf"][k, 0], "surrogate", "surrogate − meas."), (e["bmad"][k, 0], "Bmad", "Bmad − meas."),
                (p["bmad"][kp, 0], "Bmad, PDES fit", "Bmad, PDES fit − meas.")]
        vl = max(np.percentile(np.abs(c - me), 99.7) for c, _, _ in cols)
        show(ax[i, 0], me, vm, "measured" if i == 0 else None)
        for j, (c, nm, dn) in enumerate(cols):
            show(ax[i, 1 + j], c, vm, nm if i == 0 else None)
            resid(ax[i, 4 + j], c - me, vl, dn if i == 0 else None)
            ax[i, 4 + j].set_xlabel(f"distance {np.abs(c - me).sum():.2f}", fontsize=7, labelpad=1)
        t = next(q["name"] for b in SEL if b["run"] == r for j2, q in enumerate(b["steps"]) if j2 == st)
        ax[i, 0].text(-0.04, 0.5, fmt_t(t) + ("\ntonight's\nbase row" if r == "B10" else ""),
                      transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=8)
    scalebars(ax[-1, 0], 0)
    fig.suptitle(f"Surrogate and Bmad at the fitted state (fit on the energy budget unless marked), {SIGN[0]}", fontsize=10, y=1.0)
    save(fig, "bmad_gallery")


def fig_bmad_proj():
    e = dict(np.load(FD / "bmad_s2e_efb_probe_D1203_E_E.npz"))
    want = [("B04", 4), ("B10", 2), ("B14", 4), ("B15", 4)]
    bt = [3.05e-5 / (CAL[q] * 1e-6) for q in (0, 1)]
    me_px = 3.05e-5 / ETA_M * E_GEV * 1e3
    fig, ax = plt.subplots(len(want), 3, figsize=(11, 2.0 * len(want)), gridspec_kw={"hspace": 0.45, "wspace": 0.2})
    for i, (r, st) in enumerate(want):
        k = int(np.nonzero((e["run"] == r) & (e["step"] == st))[0][0])
        t = next(q["name"] for b in SEL if b["run"] == r for j2, q in enumerate(b["steps"]) if j2 == st)
        for j, (a, nm, x, xl) in enumerate(((lambda v: v[k, 0].sum(0), f"{SIGN[0]}: current profile", np.arange(300) * bt[0], "position along the bunch [µm]"),
                                            (lambda v: v[k, 1].sum(0), f"{SIGN[1]}: current profile", np.arange(300) * bt[1], "position along the bunch [µm]"),
                                            (lambda v: v[k].sum(1), "XTCAV off: energy spectrum", np.arange(160) * me_px, "energy [MeV, arbitrary zero]"))):
            src = (e["meas"], e["cnf"], e["bmad"]) if j < 2 else (e["meas_off"], e["cnf_off"], e["bmad_off"])
            me, cn, bm = (a(v) for v in src)
            g = ax[i, j]
            g.fill_between(x, me, color="#cccccc", label="measured", step="mid")
            g.plot(x, cn, color=A_COL, lw=1.4, label="surrogate", drawstyle="steps-mid")
            g.plot(x, bm, color="#6a4ce2", lw=1.4, label="Bmad", drawstyle="steps-mid", ls="--")
            nz = np.nonzero((me + cn + bm) > 1e-4)[0]
            g.set_xlim(x[max(nz[0] - 5, 0)], x[min(nz[-1] + 5, len(x) - 1)])
            g.set_yticks([])
            if i == 0:
                g.set_title(nm, fontsize=9)
            if i == len(want) - 1:
                g.set_xlabel(xl)
            if j == 0:
                g.set_ylabel(fmt_t(t) + ("\nbase row" if r == "B10" else ""), rotation=0, ha="right", va="center")
    ax[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Projections at the fitted state (fit on the energy budget): measured, surrogate and Bmad", fontsize=10, y=1.0)
    save(fig, "bmad_projections")


def fig_starts():
    R = REPO / "results/stageG/slicebpm"
    states = [("response_D1203_r1_B10_2_v1.json", "PDES fit, random start (morning file)", P_COL, "s"),
              ("response_D1203_E_B10_2_v1.json", "energy budget, prior start (tonight)", A_COL, "o"),
              ("response_D1203_Er1_B10_2_v1.json", "energy budget, random start 1", "#7fb2ee", "^"),
              ("response_D1203_Er2_B10_2_v1.json", "energy budget, random start 2", "#0d4d99", "v"),
              ("response_D1203_sub_B10_2_v1.json", "restricted fit (dropped)", "#999999", "x")]
    movers = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k, (f, lab, col, mk) in enumerate(states):
        inp = json.loads((R / f).read_text())["state"]["inputs"]
        v = [inp[m.replace("_x", "_xOffset").replace("_y", "_yOffset")] * 1e3 for m in movers]
        ax.plot(np.arange(8) + (k - 2) * 0.1, v, mk, ms=7, color=col, label=lab, markeredgecolor="white" if mk != "x" else col)
    ax.axhline(0, color=INK2, lw=0.8)
    for x in (2, 3, 4, 5):
        ax.axvspan(x - 0.4, x + 0.4, color="#f3f3f3", zorder=0)
    ax.set_xticks(range(8))
    ax.set_xticklabels(movers)
    ax.set_ylabel("fitted beam–sextupole offset [mm]")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax.set_title("Fitted mover offsets (shaded: the four axes paired tonight)", fontsize=10, loc="left")
    ax.set_ylim(-2.0, 2.2)
    save(fig, "movers")


def fig_jacobian():
    R = REPO / "results/stageG/slicebpm"
    files = [("response_D1203_r1_B10_2_v1.json", "PDES fit (morning file)", P_COL, "--"),
             ("response_D1203_E_B10_2_v1.json", "energy budget, prior start (tonight)", A_COL, "-"),
             ("response_D1203_Er1_B10_2_v1.json", "random start 1", "#7fb2ee", "-"),
             ("response_D1203_Er2_B10_2_v1.json", "random start 2", "#0d4d99", "-")]
    axes = ["S2ER_xOffset", "S2EL_yOffset", "S2EL_xOffset", "S2ER_yOffset"]
    chans = [("x1", "Δx, BPM 3156"), ("y1", "Δy, BPM 3156"), ("x2", "Δx, BPM 3218"), ("y2", "Δy, BPM 3218")]
    fig, ax = plt.subplots(4, 4, figsize=(13, 8.5), sharex=True, sharey="row", gridspec_kw={"hspace": 0.25, "wspace": 0.08})
    for f, lab, col, ls in files:
        r = json.loads((R / f).read_text())
        g = next(q for q in r["grid"] if q["dL1_deg"] == 0 and q["dL2_deg"] == 0)
        e = np.asarray(g["delta_edges"])
        E = 0.5 * (e[1:] + e[:-1]) * r["E_ref_GeV"] * 1e3
        q = np.asarray(g["q_drive"]) + np.asarray(g["q_witness"])
        ok = np.convolve(q, np.ones(5) / 5, "same") > 0.05 * q.max()
        for i, (c, cn) in enumerate(chans):
            J = np.asarray(g[f"J_{c}"])
            for j, a in enumerate(axes):
                y = J[:, r["movers"].index(a)] * r["h_um"]
                w = np.ones(5)                                  # 10 MeV running mean, charge-weighted
                y = np.convolve(y * q, w, "same") / np.maximum(np.convolve(q, w, "same"), 1e-30)
                y = np.where(ok, y, np.nan)
                ax[i, j].plot(E, y, ls, color=col, lw=1.4, label=lab)
                if i == 0:
                    ax[i, j].set_title(f"move {a.replace('Offset', '')} by 200 µm", fontsize=9)
                if j == 0:
                    ax[i, j].set_ylabel(f"{cn} [µm]")
    for a in ax.flat:
        a.axhline(0, color=GRID, lw=0.8, zorder=0)
    for j in range(4):
        ax[-1, j].set_xlabel("energy − 10 GeV [MeV]")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.1)
    fig.suptitle("Slice-BPM response to the four paired movers at tonight's base row, from each fitted state", fontsize=10, y=0.93)
    save(fig, "jacobian")


def fig_runtime():
    base = REPO / "results/stageG/slicebpm/runtime_test_E_B10_2"
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    cols = [A_COL, P_COL, C3, "#6a4ce2"]
    for s in range(4):
        r = json.loads((base / f"seed{s}" / "result.json").read_text())
        ax[0].plot(range(len(r["return"])), [q[1] for q in r["return"]], "-o", ms=4, color=cols[s], label=f"simulated machine {s + 1}")
        ax[1].plot(range(len(r["overlap_y"])), [q[1] for q in r["overlap_y"]], "-o", ms=4, color=cols[s])
    for a, t in zip(ax, ("Return to the reference after a 0.30 / −0.25 mm detune", "Drive–witness overlap in y")):
        a.axhline(1, color=INK2, lw=0.8, ls=":")
        a.set_title(t, fontsize=9, loc="left")
        a.set_xlabel("scan number (each: scan → step → type moves)")
    ax[0].set_ylabel("remaining miss [noise σ]")
    for a in ax:
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax[0].legend(fontsize=7.5)
    save(fig, "runtime_test")


def fig_reanchor():
    """Tonight's re-anchor tested on 12-03's 20:00 block as if it were new: PVs only vs L2 scan vs re-anchored."""
    d = dict(np.load(FD / "reanchor_test.npz"))
    tv = {k: np.abs(d[f"model_{k}"] - d["meas"]).sum((-2, -1)).mean(0) for k in ("zero", "scan", "fitted")}
    fig = plt.figure(figsize=(15, 5.4))
    gs = fig.add_gridspec(3, 8, width_ratios=[1.5, 0.25, 1, 1, 1, 1, 1, 1], wspace=0.04, hspace=0.35)
    a = fig.add_subplot(gs[0:2, 0])
    a.plot(d["scan_grid"], d["scan_loss"], "-o", ms=4, color=A_COL)
    a.set_xlabel("L2 offset tried [deg] (L1 offset 0)")
    a.set_ylabel("image loss of the block")
    a.set_title("1. coarse L2 scan", fontsize=9, loc="left")
    b = fig.add_subplot(gs[2, 0])
    x = np.arange(len(d["name"]))
    for k, col, lab in (("zero", "#999999", "PVs only"), ("scan", "#7fb2ee", "after the L2 scan"), ("fitted", A_COL, "re-anchored")):
        b.plot(x, tv[k], "-o", ms=4, color=col, label=f"{lab} ({tv[k].mean():.2f})")
    b.set_xticks(x)
    b.set_xticklabels([fmt_t(n) for n in d["name"]], fontsize=7)
    b.set_ylabel("image distance")
    b.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    picks = [0, 3, 5]
    for i, k in enumerate(picks):
        me = d["meas"][0, k]
        vm = me.max()
        z, f = d["model_zero"][0, k], d["model_fitted"][0, k]
        vl = max(np.percentile(np.abs(z - me), 99.7), np.percentile(np.abs(f - me), 99.7))
        cells = [(me, None, "measured"), (z, None, "PVs only"), (z - me, "r", "PVs only − meas."),
                 (f, None, "re-anchored"), (f - me, "r", "re-anchored − meas."), (d["meas_off"][k], None, "measured, XTCAV off")]
        for j, (img, kind, nm) in enumerate(cells):
            ax = fig.add_subplot(gs[i, 2 + j])
            if kind == "r":
                resid(ax, img, vl, nm if i == 0 else None)
                ax.set_xlabel(f"distance {np.abs(img).sum():.2f}", fontsize=7, labelpad=1)
            else:
                show(ax, img, img.max() if j == 5 else vm, nm if i == 0 else None)
            if j == 0:
                ax.text(-0.04, 0.5, fmt_t(d["name"][k]), transform=ax.transAxes, ha="right", va="center", fontsize=8)
    o = d["offsets"][2]
    fig.suptitle(f"Tonight's re-anchor, tested on 12-03 20:00–20:30 as if it were a new block: block offsets L1 {o[0]:+.2f}°, "
                 f"L2 {o[1]:+.2f}° ({SIGN[0]})", fontsize=10, y=0.98)
    save(fig, "reanchor")


FIGS = {"drift": fig_drift, "blocks": fig_blocks, "steps": fig_steps, "gallery_day": fig_gallery_day,
        "gallery_extremes": fig_gallery_extremes, "gallery_heldout": fig_gallery_heldout, "mean_resid": fig_mean_resid,
        "projections": fig_projections, "scan_sign": fig_scan, "bmad_scores": fig_bmad, "bmad_gallery": fig_bmad_gallery, "bmad_projections": fig_bmad_proj,
        "movers": fig_starts, "jacobian": fig_jacobian, "runtime_test": fig_runtime, "reanchor": fig_reanchor}

if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
