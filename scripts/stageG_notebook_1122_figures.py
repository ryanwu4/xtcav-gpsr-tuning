"""Notebook figures of 2026-11-22 (entry "After the energy correction ..."), CPU. Reads the caches of
stageG_notebook_1122_render.py, the fit files, the Bmad-probe scores, the known-answer scores and the saved beams of
the wake / CSR switch rows.

  PYTHONPATH=$PWD/src python scripts/stageG_notebook_1122_figures.py [names ...] [--copy]
-> results/stageG/notebook_1122/<name>.png   (--copy: lab-notebook/images/2026-11-22_stageG_<name>.png)

  scan_gallery      measured / surrogate / Bmad along three L2 scans, reduced fit
  fit_sequence      surrogate and Bmad images of each probed fit at three steps
  corner_<run>_<step>  6-D phase space at the XTCAV, Bmad against surrogate
  lps               longitudinal phase space at four steps, with the witness enlarged
  settings          the 39 fitted settings: full fit, reduced fit, three restarts
  known_answer      true against recovered settings, two tests x two fits
  known_answer_images  truth and the Bmad images of the recovered states
  witness_ridges    witness curvature in the images (metric of results/stageG/witness_curvature/analyze.py)
  witness_chain     the witness's z-energy distribution along the machine: reference, BC20 CSR off, wakes off
  energy_profiles   energy projections: band intensities
  scan_trends       separation and band widths along every scan
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage, signal

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "notebook_1122"
FITS = REPO / "results" / "stageE" / "fits"
DATA = REPO / "data"
NB = REPO.parent / "lab-notebook" / "images"
INK, MUTED, FAINT, GRID, BAND = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1", "#F1F2F5"
BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d64545"
CM_INK = LinearSegmentedColormap.from_list("ink", ["#ffffff", "#c8cbd1", "#6B7280", "#22262E"])
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": FAINT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "text.color": INK, "axes.titlecolor": INK, "figure.facecolor": "white", "savefig.facecolor": "white"})

MAIN_FIT = "E331_H_long_limits_psdl1_gain088_sub05f_from_fit"
DELAY = {"16032": 7.16, "16023": 8.16, "16033": 9.16}
ETA_EFF_M = 0.044                    # the fitted states' dispersion at the model's screen x the factor on the energy axis
PLAIN = {
    "SOL10111:solenoid_field_scale": "gun solenoid", "GUNF:rf_field_scale": "gun field", "GUNF:theta0_deg": "gun phase",
    "laser_timing_ps": "laser timing", "L0AF_phase_offset_deg": "L0A phase", "L0BPhaseSet": "L0B phase",
    "distgen:total_charge:value": "bunch charge", "drive_fraction": "drive fraction",
    "distgen:t_dist:dists:d2:avg_t:value": "laser delay", "distgen:t_dist:dists:d1:sigma_t:value": "witness pulse length",
    "distgen:t_dist:dists:d2:sigma_t:value": "drive pulse length", "distgen:r_dist:sigma_xy:value": "laser spot size",
    "distgen:r_dist:truncation_radius:value": "laser truncation radius", "distgen:start:MTE:value": "cathode MTE",
    "BC14EnergyOffset": "BC14 energy setpoint", "BC20EnergyOffset": "BC20 energy setpoint",
    "Q19851kG": "BC20 launch quad 851", "Q19871kG": "BC20 launch quad 871",
    "S1ELkG": "S1EL strength", "S2ELkG": "S2EL strength", "S3ELkG": "S3EL strength",
    "S1ER_dkG": "S1ER − S1EL strength", "S2ER_dkG": "S2ER − S2EL strength", "S3ER_dkG": "S3ER − S3EL strength",
    "S1EL_xOffset": "S1EL offset x", "S1EL_yOffset": "S1EL offset y", "S2EL_xOffset": "S2EL offset x",
    "S2EL_yOffset": "S2EL offset y", "S2ER_xOffset": "S2ER offset x", "S2ER_yOffset": "S2ER offset y",
    "S1ER_xOffset": "S1ER offset x", "S1ER_yOffset": "S1ER offset y",
    "ff:Q5FFkG": "FF quad Q5FF", "ff:Q4FFkG": "FF quad Q4FF", "ff:Q3FFkG": "FF quad Q3FF", "ff:XC1FFkG": "FF corrector XC1FF",
    "ff:YC1FFkG": "FF corrector YC1FF", "ff:YC2FFkG": "FF corrector YC2FF", "ff:XC3FFkG": "FF corrector XC3FF",
}
GROUPS = [("Injector", list(PLAIN)[:14]), ("Energy setpoints, BC20 launch quads", list(PLAIN)[14:18]),
          ("BC20 sextupole strengths", list(PLAIN)[18:24]), ("BC20 sextupole offsets", list(PLAIN)[24:32]),
          ("Final focus", list(PLAIN)[32:])]
MEASURED = {"drive_fraction", "S1ELkG", "S1ER_yOffset", "S2ER_yOffset"}        # recovered in all four known-answer fits


# ---------------------------------------------------------------------------------------------------- helpers
def load_main():
    return json.loads((OUT / "main.json").read_text()), np.load(OUT / "main.npz")


def px_scales(J):
    m = J["model"]
    px_z = 1e6 * m["pixel_m"] / (m["cal_scaled"] * (1.0 + m["veff_frac"]))        # bunch um per pixel
    px_e = m["pixel_m"] / ETA_EFF_M * m["E_ref"] * 1e-6                           # MeV per pixel
    return px_z, px_e


def show(ax, im, vmax):
    ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax, interpolation="antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def scale_bar(ax, px_z, px_e, shape):
    ny, nx = shape
    x1, y0 = nx - 14, 22
    ax.plot([x1 - 100 / px_z, x1], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
    ax.plot([x1, x1], [y0, y0 + 100 / px_e], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(x1 - 50 / px_z, y0 - 3, "100 µm", color="white", fontsize=5.8, ha="center", va="top")
    ax.text(x1 - 4, y0 + 50 / px_e + 2, "100 MeV", color="white", fontsize=5.8, ha="right", va="center")


def tv_tag(ax, v, label="TV"):
    ax.text(0.97, 0.06, f"{label} {v:.2f}", color="white", fontsize=6.8, ha="right", va="bottom", transform=ax.transAxes,
            fontweight="bold")


def save(fig, name, copy):
    out = OUT / f"{name}.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    if copy:
        shutil.copy(out, NB / f"2026-11-22_stageG_{name}.png")
    print("->", out)


def probe_medians(probe):
    sc = json.loads((DATA / probe / "score.json").read_text())["rows"]
    return {k: float(np.median([r[k] for r in sc])) for k in ("tv_cnf_fit", "tv_bmad_fit", "tv_cnf_bmad_fit")}


# band split and ridge: results/stageG/witness_curvature/analyze.py (the 11-19 witness-curvature analysis)
def split_row(img):
    py = ndimage.gaussian_filter1d(img.sum(-1).astype(float), 2.0)
    pks = signal.find_peaks(py)[0]
    if len(pks) < 2:
        return None
    a, b = np.sort(pks[np.argsort(signal.peak_prominences(py, pks)[0])[::-1][:2]])
    return a + int(np.argmin(py[a:b + 1]))


def ridge(img, rows, frac=0.03):
    sub = img[rows]
    y = np.arange(img.shape[0])[rows]
    rs = sub.sum(1)
    ok = rs >= frac * rs.max() if rs.max() > 0 else np.zeros_like(rs, bool)
    x = np.arange(img.shape[1])
    xc = (sub * x).sum(1) / np.where(rs > 0, rs, 1)
    return y[ok], xc[ok], rs[ok]


def fit_ridge(y, xc, w):
    if len(y) < 5:
        return None
    wn = w / w.sum()
    yb = (wn * y).sum()
    sy = np.sqrt((wn * (y - yb) ** 2).sum())
    v = (y - yb) / sy
    A = np.stack([np.ones_like(v), v, v ** 2], 1) * np.sqrt(wn)[:, None]
    c = np.linalg.lstsq(A, xc * np.sqrt(wn), rcond=None)[0]
    return {"ybar": yb, "sy": sy, "c": c, "xbar": float((wn * xc).sum()), "y": y, "xc": xc}


def bands(img, cut):
    if cut is None:
        return None, None
    return fit_ridge(*ridge(img, slice(0, cut + 1))), fit_ridge(*ridge(img, slice(cut + 1, None)))


def curvature_table(C):
    """Per cached step: orientation o (+1: drive on +x in the measured image) and the oriented quadratic term of the
    witness (low-energy) band's ridge for measured / surrogate / Bmad (> 0: its low-energy end curls toward the drive)."""
    out = []
    for j in range(C["real"].shape[0]):
        rec = {"o": np.nan}
        cut_r = split_row(C["real"][j])
        w, d = bands(C["real"][j], cut_r)
        if w and d:
            rec["o"] = float(np.sign(d["xbar"] - w["xbar"]))
        for src in ("real", "cnf", "bmad"):
            cut = split_row(C[src][j])
            w, d = bands(C[src][j], cut)
            rec[src] = {"cut": cut, "w": w, "d": d,
                        "c2w": rec["o"] * w["c"][2] if w else np.nan, "c2d": rec["o"] * d["c"][2] if d else np.nan}
        out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------------- figures
def fig_scan_gallery(copy):
    J, C = load_main()
    px_z, px_e = px_scales(J)
    rows = J["rows"]
    by = {}
    for k, q in enumerate(rows):
        by.setdefault(q["run"], []).append(k)
    runs, ncol = ["16032", "16023", "16033"], 5
    iw = 2.0
    ih = iw * 160 / 300
    gx, gy, left, top, head, bgap = 0.06, 0.05, 1.05, 1.15, 0.42, 0.28
    W = left + ncol * iw + (ncol - 1) * gx + 0.25
    H = top + len(runs) * (head + 3 * ih + 2 * gy) + (len(runs) - 1) * bgap + 0.2
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    fig.text(fx(0.3), fy(H - 0.32), "The reduced fit along three L2 scans", fontsize=13, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.55),
             "Measured screen image, the surrogate at the fitted state and Bmad at the same state, at five fitted steps of one run per laser delay.\n"
             "Time is horizontal and energy vertical (scale bars: bunch length and energy, the latter approximate); the drive is the upper band.\n"
             "Colour scale set by the measured image of each column. TV = image error against the measured image (0 = identical, 2 = no overlap).",
             fontsize=8, color=MUTED, va="top", linespacing=1.4)
    y = H - top
    for b, run in enumerate(runs):
        ks = by[run]
        pick = [ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, ncol)]
        y -= head
        fig.text(fx(0.3), fy(y + 0.24), f"Run {run}", fontsize=10, fontweight="bold", va="center")
        fig.text(fx(left + 0.3), fy(y + 0.24), f"laser delay {DELAY[run]:.2f} ps   ·   L2 scan {rows[ks[0]]['scan_deg']:+.2f}° to {rows[ks[-1]]['scan_deg']:+.2f}°"
                 f"   ·   {len(ks)} fitted steps", fontsize=8, color=MUTED, va="center")
        for c, k in enumerate(pick):
            x = left + c * (iw + gx)
            fig.text(fx(x + iw / 2), fy(y + 0.04), f"scan {rows[k]['scan_deg']:+.2f}°", fontsize=7.5, color=MUTED, ha="center", va="bottom")
            vmax = float(np.percentile(C["real"][k], 99.7))
            for r, src in enumerate(("real", "cnf", "bmad")):
                ax = fig.add_axes([fx(x), fy(y - (r + 1) * ih - r * gy), fx(iw), fy(ih)])
                show(ax, C[src][k], vmax)
                if src != "real":
                    tv_tag(ax, rows[k][f"tv_{src}"])
                if b == 0 and c == 0 and r == 0:
                    scale_bar(ax, px_z, px_e, C["real"][k].shape)
        for r, lab in enumerate(("Measured", "Surrogate", "Bmad")):
            fig.text(fx(left - 0.1), fy(y - (r + 0.5) * ih - r * gy), lab, fontsize=8.5, ha="right", va="center",
                     fontweight="bold" if r == 0 else "normal", color=INK if r == 0 else (BLUE if r == 1 else INK))
        y -= 3 * ih + 2 * gy + bgap
    save(fig, "scan_gallery", copy)


SEQ_ROWS = [("prior", "No fit: prior state with the first new priors\n(L1 offset −3.5°)"),
            ("l1m3", "First fit with new priors\n(L1 offset near −3°, correctors at zero)"),
            ("l1readback", "L1 offset +0.5°, delays from the injector TCAV\n(settings free over the training range)"),
            ("limited", "Same, every setting limited to 2σ"),
            ("standing_full", "Standing set-up, full fit\n(1 ps delay step, scan gain near 0.88)"),
            ("standing_reduced", "Standing set-up, reduced fit")]


def fig_fit_sequence(copy):
    S = json.loads((OUT / "seq.json").read_text())
    C = np.load(OUT / "seq.npz")
    steps = [tuple(s) for s in S["show"]]
    iw = 1.5
    ih = iw * 160 / 300
    gx, gpair, gy, left, top, right = 0.04, 0.2, 0.07, 3.15, 1.75, 2.45
    W = left + len(steps) * (2 * iw + gx) + (len(steps) - 1) * gpair + right
    H = top + ih + 0.3 + len(SEQ_ROWS) * ih + (len(SEQ_ROWS) - 1) * gy + 0.25
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    fig.text(fx(0.3), fy(H - 0.32), "What each change to the fit did, seen in Bmad", fontsize=13, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.55),
             "Each row is one fit of the 12 streaked E331 scans. For three steps (one run per laser delay) the surrogate's image at the fitted state\n"
             "and the Bmad image of the same state are shown side by side; where they differ, the surrogate's gain is not real.\n"
             "Numbers at the right: median image error over all 237 fitted steps. TV in a panel = error against the measured image at that step.",
             fontsize=8, color=MUTED, va="top", linespacing=1.4)
    xs = [left + j * (2 * iw + gx + gpair) for j in range(len(steps))]
    y_meas = H - top - ih
    for j, (run, step) in enumerate(steps):
        real = C[f"standing_reduced_real_{run}_{step}"]
        vmax = float(np.percentile(real, 99.7))
        fig.text(fx(xs[j] + iw + gx / 2), fy(y_meas + ih + 0.30), f"Run {run}", fontsize=9.5, fontweight="bold", ha="center", va="bottom")
        fig.text(fx(xs[j] + iw + gx / 2), fy(y_meas + ih + 0.10), f"laser delay {DELAY[run]:.2f} ps", fontsize=7.5, color=MUTED, ha="center", va="bottom")
        ax = fig.add_axes([fx(xs[j] + iw / 2 + gx / 2), fy(y_meas), fx(iw), fy(ih)])
        show(ax, real, vmax)
        for k, lab in enumerate(("surrogate", "Bmad")):
            fig.text(fx(xs[j] + k * (iw + gx) + iw / 2), fy(y_meas - 0.09), lab, fontsize=7.5, color=BLUE if k == 0 else INK,
                     ha="center", va="top")
        for r, (tag, _) in enumerate(SEQ_ROWS):
            yy = y_meas - 0.3 - (r + 1) * ih - r * gy
            for k, src in enumerate(("cnf", "bmad")):
                ax = fig.add_axes([fx(xs[j] + k * (iw + gx)), fy(yy), fx(iw), fy(ih)])
                show(ax, C[f"{tag}_{src}_{run}_{step}"], vmax)
                tv_tag(ax, S["points"][tag]["tv"][f"{run}_{step}"][src])
    fig.text(fx(left - 0.15), fy(y_meas + ih / 2), "Measured", fontsize=9.5, fontweight="bold", ha="right", va="center")
    xr = W - right + 0.2
    for k, lab in enumerate(("surrogate\nvs measured", "Bmad\nvs measured", "surrogate\nvs Bmad")):
        fig.text(fx(xr + 0.32 + k * 0.72), fy(y_meas - 0.02), lab, fontsize=6.8, color=MUTED, ha="center", va="top", linespacing=1.1)
    for r, (tag, lab) in enumerate(SEQ_ROWS):
        yy = y_meas - 0.3 - (r + 1) * ih - r * gy
        strong = tag == "standing_reduced"
        if strong:
            fig.patches.append(matplotlib.patches.FancyBboxPatch((fx(0.12), fy(yy - 0.035)), fx(W - 0.24), fy(ih + 0.07),
                               boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure, facecolor=BAND, edgecolor="none", zorder=-1))
        fig.text(fx(left - 0.15), fy(yy + ih / 2), lab, fontsize=8, ha="right", va="center", linespacing=1.25,
                 fontweight="bold" if strong else "normal")
        med = probe_medians(S["points"][tag]["probe"])
        for k, key in enumerate(("tv_cnf_fit", "tv_bmad_fit", "tv_cnf_bmad_fit")):
            fig.text(fx(xr + 0.32 + k * 0.72), fy(yy + ih / 2), f"{med[key]:.2f}", fontsize=9, ha="center", va="center",
                     fontweight="bold" if (strong or k == 1) else "normal", color=INK if k == 1 else MUTED)
    save(fig, "fit_sequence", copy)


def hpd_levels(Hh, fracs):
    s = np.sort(Hh.ravel())[::-1]
    c = np.cumsum(s) / s.sum()
    return sorted(s[min(np.searchsorted(c, f), len(s) - 1)] for f in fracs)


def phase_coords(p):
    """cheetah (x, px, y, py, tau, delta) -> x um, x' urad, y um, y' urad, z um (head positive), delta %."""
    return np.stack([1e6 * p[:, 0], 1e6 * p[:, 1], 1e6 * p[:, 2], 1e6 * p[:, 3], -1e6 * p[:, 4], 100 * p[:, 5]], 1)


def clouds(C, tag):
    out = {}
    for src, k in (("bmad", 1), ("cnf", 0)):
        p, q, nd = phase_coords(C[f"cloud_{src}_{tag}"]), C[f"q_{src}_{tag}"].astype(float), int(C[f"nd_{tag}"][k])
        out[src] = [(p[:nd], q[:nd]), (p[nd:], q[nd:])]
    return out


def moments(b):
    (d, qd), (w, qw) = b
    m = lambda a, q: float(np.average(a, weights=q))
    s = lambda a, q: float(np.sqrt(np.average((a - m(a, q)) ** 2, weights=q)))
    return {"spacing": m(d[:, 4], qd) - m(w[:, 4], qw), "szd": s(d[:, 4], qd), "szw": s(w[:, 4], qw),
            "dx": m(d[:, 0], qd) - m(w[:, 0], qw), "sxd": s(d[:, 0], qd), "sxw": s(w[:, 0], qw),
            "dE": m(d[:, 5], qd) - m(w[:, 5], qw), "share": float(qd.sum() / (qd.sum() + qw.sum()))}


def fig_corner(tag, copy):
    J, C = load_main()
    run, step = tag.split("_")
    row = next(q for q in J["rows"] if q["run"] == run and q["step"] == int(step))
    B = clouds(C, tag)
    names = ["x [µm]", "x′ [µrad]", "y [µm]", "y′ [µrad]", "z [µm]", "δ [%]"]
    allc = np.concatenate([B["bmad"][0][0], B["bmad"][1][0], B["cnf"][0][0], B["cnf"][1][0]])
    lim = []
    for j in range(6):
        lo, hi = np.percentile(allc[:, j], [0.7, 99.3])
        pad = 0.10 * (hi - lo)
        lim.append((lo - pad, hi + pad))
    fig, axes = plt.subplots(6, 6, figsize=(12.5, 12.5))
    nb = 70
    for r in range(6):
        for c in range(6):
            ax = axes[r, c]
            if c > r:
                ax.axis("off")
                continue
            if r == c:
                bins = np.linspace(*lim[c], 90)
                for src, col in (("bmad", INK), ("cnf", BLUE)):
                    for k, ls in ((0, "-"), (1, "--")):
                        xv, w = B[src][k][0][:, c], B[src][k][1]
                        h, e = np.histogram(xv, bins, weights=w)
                        h = h / np.diff(e) * 1e9
                        if src == "bmad" and k == 0:
                            ax.fill_between(e[:-1], h, step="post", color=MUTED, alpha=0.2, lw=0)
                        ax.step(e[:-1], h, where="post", color=col, lw=1.0 if src == "bmad" else 1.3, ls=ls)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.set_xlim(lim[c])
            else:
                for src, col in (("bmad", INK), ("cnf", BLUE)):
                    for k, ls in ((0, "-"), (1, "--")):
                        xy, w = B[src][k]
                        Hh, xe, ye = np.histogram2d(xy[:, c], xy[:, r], nb, range=[lim[c], lim[r]], weights=w)
                        Hh = ndimage.gaussian_filter(Hh, 1.3)
                        if Hh.sum() <= 0:
                            continue
                        lv = hpd_levels(Hh, (0.9, 0.5))
                        if len(set(lv)) < 2:
                            continue
                        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                        if src == "bmad" and k == 0:
                            ax.contourf(xc, yc, Hh.T, levels=[lv[0], lv[1], Hh.max() * 1.01], colors=["#e4e5e8", "#c5c8ce"], zorder=1)
                        ax.contour(xc, yc, Hh.T, levels=lv, colors=[col], linestyles=ls, linewidths=0.9 if src == "bmad" else 1.15,
                                   zorder=3 if src == "cnf" else 2)
                ax.set_xlim(lim[c]); ax.set_ylim(lim[r])
            if r == 5:
                ax.set_xlabel(names[c], fontsize=9)
            else:
                ax.set_xticklabels([])
            if c == 0 and r > 0:
                ax.set_ylabel(names[r], fontsize=9)
            elif c != r:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7.5)
    h_ = [Patch(facecolor="#c5c8ce", edgecolor=INK, label="Bmad drive (50 / 90 % contours)"),
          Line2D([], [], color=INK, ls="--", label="Bmad witness"),
          Line2D([], [], color=BLUE, ls="-", lw=1.3, label="surrogate drive"),
          Line2D([], [], color=BLUE, ls="--", lw=1.3, label="surrogate witness")]
    fig.legend(handles=h_, loc="upper right", bbox_to_anchor=(0.97, 0.93), fontsize=9.5)
    mb, mc = moments(B["bmad"]), moments(B["cnf"])
    info = (f"run {run}, L2 scan {row['scan_deg']:+.2f}° (laser delay {DELAY.get(run, float('nan')):.2f} ps), reduced fit\n\n"
            f"                              Bmad   surrogate\n"
            f"spacing [µm]               {mb['spacing']:7.1f}   {mc['spacing']:7.1f}\n"
            f"drive σz [µm]              {mb['szd']:7.1f}   {mc['szd']:7.1f}\n"
            f"witness σz [µm]            {mb['szw']:7.1f}   {mc['szw']:7.1f}\n"
            f"x offset drive − witness   {mb['dx']:7.0f}   {mc['dx']:7.0f}\n"
            f"drive σx [µm]              {mb['sxd']:7.0f}   {mc['sxd']:7.0f}\n"
            f"witness σx [µm]            {mb['sxw']:7.0f}   {mc['sxw']:7.0f}\n"
            f"energy gap [%]             {mb['dE']:7.2f}   {mc['dE']:7.2f}\n"
            f"drive charge share         {mb['share']:7.2f}   {mc['share']:7.2f}\n\n"
            f"image error against measured: Bmad {row['tv_bmad']:.2f}, surrogate {row['tv_cnf']:.2f};\n"
            f"surrogate against Bmad {row['tv_cnf_bmad']:.2f}.\n"
            f"Both beams at the XTCAV entrance, as the fit's screen model takes them.\n"
            f"z > 0 is the head; δ is relative to 10 GeV. Diagonal = charge density.")
    fig.text(0.56, 0.80, info, fontsize=9, family="monospace", va="top", color=INK, linespacing=1.35)
    fig.suptitle(f"6-D phase space at the XTCAV, reduced fit: Bmad against the surrogate at the same settings", x=0.03, y=0.985,
                 ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.05, top=0.955, wspace=0.08, hspace=0.08)
    save(fig, f"corner_{tag}", copy)


def fig_lps(copy):
    J, C = load_main()
    tags = [f"{r}_{s}" for r, s in J["clouds"]]
    fig, axes = plt.subplots(2, len(tags), figsize=(3.3 * len(tags), 6.6))
    for j, tag in enumerate(tags):
        run, step = tag.split("_")
        row = next(q for q in J["rows"] if q["run"] == run and q["step"] == int(step))
        B = clouds(C, tag)
        for r in range(2):
            ax = axes[r, j]
            ref = np.concatenate([B["bmad"][1][0], B["cnf"][1][0]]) if r else np.concatenate([b[0] for s in B.values() for b in s])
            zl = np.percentile(ref[:, 4], [0.5, 99.5]); dl = np.percentile(ref[:, 5], [0.5, 99.5])
            zl = (zl[0] - 0.12 * np.ptp(zl), zl[1] + 0.12 * np.ptp(zl)); dl = (dl[0] - 0.12 * np.ptp(dl), dl[1] + 0.12 * np.ptp(dl))
            pb = np.concatenate([B["bmad"][0][0], B["bmad"][1][0]]) if not r else B["bmad"][1][0]
            Hh, xe, ye = np.histogram2d(pb[:, 4], pb[:, 5], 160, range=[zl, dl])
            ax.imshow(np.log1p(ndimage.gaussian_filter(Hh, 0.6)).T, origin="lower", aspect="auto", cmap=CM_INK,
                      extent=[zl[0], zl[1], dl[0], dl[1]], interpolation="antialiased")
            for k, ls in ((0, "-"), (1, "--")):
                if r and k == 0:
                    continue
                xy = B["cnf"][k][0]
                Hc, xe, ye = np.histogram2d(xy[:, 4], xy[:, 5], 110, range=[zl, dl])
                Hc = ndimage.gaussian_filter(Hc, 1.2)
                if Hc.sum() > 0:
                    lv = hpd_levels(Hc, (0.9, 0.5))
                    if len(set(lv)) == 2:
                        ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), Hc.T, levels=lv, colors=[BLUE], linewidths=1.1, linestyles=ls)
            ax.set_xlim(zl); ax.set_ylim(dl)
            ax.tick_params(labelsize=7.5)
            if r == 0:
                ax.set_title(f"Run {run}, scan {row['scan_deg']:+.2f}°", fontsize=9.5, fontweight="bold", loc="left")
            else:
                mb, mc = moments(B["bmad"]), moments(B["cnf"])
                ax.text(0.03, 0.97, f"witness σz  Bmad {mb['szw']:.0f} µm, surrogate {mc['szw']:.0f} µm", transform=ax.transAxes,
                        fontsize=7.5, va="top", color=INK)
                ax.set_xlabel("z [µm]   (head → right)", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(("both bunches" if r == 0 else "witness only") + "\nδ [%]", fontsize=8.5)
    h_ = [Patch(facecolor=MUTED, label="Bmad (particle density, log scale)"),
          Line2D([], [], color=BLUE, ls="-", label="surrogate drive, 50 / 90 %"), Line2D([], [], color=BLUE, ls="--", label="surrogate witness, 50 / 90 %")]
    fig.legend(handles=h_, loc="upper right", ncol=3, fontsize=8.5, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("Longitudinal phase space at the XTCAV, reduced fit", x=0.03, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.08, top=0.885, wspace=0.22, hspace=0.16)
    save(fig, "lps", copy)


def pulls_of(tag):
    d = json.loads((FITS / f"{tag}.json").read_text())
    b = min(d["fits"], key=lambda q: q["final_img_loss"])
    out = dict(b["pulls"]["E331"])
    out.update({f"ff:{k}": v["pull"] for k, v in b["ff"]["E331"].items()})
    return out


def fig_settings(copy):
    full = pulls_of("E331_H_long_limits_psdl1_gain088")
    red = pulls_of(MAIN_FIT)
    rs = [pulls_of(f"{MAIN_FIT}_r{k}") for k in (1, 2, 3)]
    keys = [k for _, g in GROUPS for k in g]
    assert set(keys) == set(full) == set(red), (set(keys) ^ set(full))
    n = len(keys)
    fig, ax = plt.subplots(figsize=(8.2, 11.2))
    y, yt, yl = 0, [], []
    for gname, g in GROUPS:
        ax.text(-2.72, y - 0.75, gname, fontsize=8.5, fontweight="bold", color=INK, va="center", ha="left", clip_on=False)
        for k in g:
            ax.plot([-2.1, 2.1], [y, y], color=GRID, lw=0.6, zorder=0)
            ax.plot([full[k], red[k]], [y, y], color=FAINT, lw=1.0, zorder=1)
            ax.scatter([q[k] for q in rs], [y] * 3, s=16, color="#8fb9ec", edgecolor="none", zorder=2)
            ax.scatter([full[k]], [y], s=34, marker="D", facecolor="white", edgecolor=INK, linewidths=1.0, zorder=3)
            ax.scatter([red[k]], [y], s=38, color=BLUE, edgecolor="white", linewidths=0.8, zorder=4)
            yt.append(y); yl.append(PLAIN[k])
            y += 1
        y += 1.4
    ax.axvline(0, color=FAINT, lw=0.8, zorder=0)
    for xv in (-2, 2):
        ax.axvline(xv, color=RED, lw=0.8, ls=":", zorder=0)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=8)
    for lab, k in zip(ax.get_yticklabels(), keys):
        if k in MEASURED:
            lab.set_fontweight("bold"); lab.set_color(INK)
    ax.set_ylim(y - 1.0, -2.0); ax.set_xlim(-2.25, 2.25)
    ax.set_xlabel("fitted value − prior centre, in prior widths (σ)", fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    h_ = [Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=INK, label="full fit"),
          Line2D([], [], marker="o", ls="", color=BLUE, label="reduced fit"),
          Line2D([], [], marker="o", ls="", color="#8fb9ec", markersize=4, label="three restarts of the reduced fit"),
          Line2D([], [], color=RED, ls=":", label="hard limit (2σ)")]
    ax.legend(handles=h_, loc="lower right", fontsize=8, bbox_to_anchor=(1.0, 1.005), ncol=2)
    fig.suptitle("The 39 fitted settings: what the reduction removes and what it keeps", x=0.03, y=0.985, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.962, "Standing set-up, E331. Bold names: recovered in every known-answer fit.", fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.05, top=0.915)
    save(fig, "settings", copy)


KA = [("E331_R_reduced1119", "Test 1: truth = the reduced fit's settings", "full fit"),
      ("E331_R_reduced1119_sub05f_from_fit", "", "reduced fit"),
      ("E331_R_full1119", "Test 2: truth = the full fit's settings", "full fit"),
      ("E331_R_full1119_sub05f_from_fit", "", "reduced fit")]


def fig_known_answer(copy):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 10.0))
    for n, (tag, title, kind) in enumerate(KA):
        ax = axes[n % 2, n // 2]
        d = json.loads((FITS / f"{tag}.recovery.json").read_text())
        pi = d["per_input"]
        ax.plot([-2.3, 2.3], [-2.3, 2.3], color=FAINT, lw=1.0, zorder=0)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        named = []
        for k, v in pi.items():
            good = k in MEASURED
            ax.scatter([v["true"]], [v["fitted"]], s=42 if good else 22, color=BLUE if good else MUTED, edgecolor="white",
                       linewidths=0.6, zorder=3 if good else 2)
            if good or abs(v["true"]) > 1.2 or (abs(v["fitted"] - v["true"]) > 0.45 and abs(v["fitted"]) > 0.35):
                named.append((v["fitted"], v["true"], k, good))
        for i, (yv, xv, k, good) in enumerate(sorted(named)):
            ax.annotate(PLAIN.get(k, k), (xv, yv), xytext=(5, 4 if i % 2 == 0 else -9), textcoords="offset points", fontsize=6.6,
                        color=BLUE if good else INK)
        ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect("equal")
        ax.text(0.03, 0.97, f"{kind}\ninput error {d['pull_error_rms']:.2f} σ   (staying at the prior: {d['pull_truth_rms']:.2f})",
                transform=ax.transAxes, fontsize=8.5, va="top", fontweight="bold", linespacing=1.4)
        if title:
            ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
        if n % 2 == 1:
            ax.set_xlabel("true setting [σ]", fontsize=9)
        if n // 2 == 0:
            ax.set_ylabel("recovered setting [σ]", fontsize=9)
    h_ = [Line2D([], [], marker="o", ls="", color=BLUE, label="recovered in all four fits"),
          Line2D([], [], marker="o", ls="", color=MUTED, markersize=4, label="other settings (named where the truth is beyond 1.2 σ, or where the fit returns a wrong non-zero value)")]
    fig.legend(handles=h_, loc="lower center", fontsize=8.5, bbox_to_anchor=(0.5, 0.004), ncol=2)
    fig.suptitle("Known-answer tests: true against recovered settings", x=0.03, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.03, 0.958, "The fit procedure applied to Bmad images of a state we chose. On the diagonal = recovered.", fontsize=8.5,
             color=MUTED, ha="left", va="top")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.095, top=0.9, wspace=0.14, hspace=0.12)
    save(fig, "known_answer", copy)


def fig_known_answer_images(copy):
    S = json.loads((OUT / "ka.json").read_text())
    C = np.load(OUT / "ka.npz")
    steps = [tuple(s) for s in S["show"]]
    iw = 1.75
    ih = iw * 160 / 300
    gx, gy, left, top, gt = 0.05, 0.06, 1.9, 1.35, 0.35
    W = left + 2 * (len(steps) * iw + (len(steps) - 1) * gx) + gt + 0.25
    H = top + 3 * ih + 2 * gy + 0.25
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    fig.text(fx(0.3), fy(H - 0.3), "Known-answer tests in images", fontsize=13, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.52), "Top: Bmad images of the chosen true state (the fit's target). Below: Bmad images of the state each fit recovered. "
             "TV = image error against the truth.", fontsize=8, color=MUTED, va="top")
    for t, (name, tags) in enumerate((("Test 1: truth = the reduced fit's settings", ("t1_full", "t1_reduced")),
                                      ("Test 2: truth = the full fit's settings", ("t2_full", "t2_reduced")))):
        x0 = left + t * (len(steps) * iw + (len(steps) - 1) * gx + gt)
        fig.text(fx(x0), fy(H - top + 0.27), name, fontsize=9.5, fontweight="bold", va="bottom")
        for j, (run, step) in enumerate(steps):
            x = x0 + j * (iw + gx)
            real = C[f"{tags[0]}_real_{run}_{step}"]
            vmax = float(np.percentile(real, 99.7))
            fig.text(fx(x + iw / 2), fy(H - top + 0.05), f"run {run}", fontsize=7.5, color=MUTED, ha="center", va="bottom")
            for r, (key, tag) in enumerate((("real", tags[0]), ("bmad", tags[0]), ("bmad", tags[1]))):
                ax = fig.add_axes([fx(x), fy(H - top - (r + 1) * ih - r * gy), fx(iw), fy(ih)])
                show(ax, C[f"{tag}_{key}_{run}_{step}"], vmax)
                if r:
                    tv_tag(ax, S["points"][tag]["tv"][f"{run}_{step}"]["bmad"])
    for r, lab in enumerate(("Truth (Bmad)", "Bmad at the state\nthe full fit recovered", "Bmad at the state\nthe reduced fit recovered")):
        fig.text(fx(left - 0.12), fy(H - top - (r + 0.5) * ih - r * gy), lab, fontsize=8, ha="right", va="center", linespacing=1.25,
                 fontweight="bold" if r == 0 else "normal")
    save(fig, "known_answer_images", copy)


def fig_witness_ridges(copy):
    J, C = load_main()
    rows = J["rows"]
    T = curvature_table(C)
    c2 = {s: np.array([t[s]["c2w"] for t in T]) for s in ("real", "cnf", "bmad")}
    c2d = {s: np.array([t[s]["c2d"] for t in T]) for s in ("real", "cnf", "bmad")}
    ok = np.isfinite(c2["real"]) & np.isfinite(c2["cnf"]) & np.isfinite(c2["bmad"])
    stats = {s: {"median_w": float(np.nanmedian(c2[s][ok])), "share_hook": float(np.mean(c2[s][ok] > 0)),
                 "median_d": float(np.nanmedian(c2d[s][ok]))} for s in c2}
    agree = {s: float(np.mean(np.sign(c2[s][ok]) == np.sign(c2["real"][ok]))) for s in ("cnf", "bmad")}
    (OUT / "witness_ridges.json").write_text(json.dumps({"n": int(ok.sum()), "stats": stats, "sign_agreement": agree}, indent=1))
    print("witness curvature, reduced fit:", int(ok.sum()), "steps", stats, "sign agreement", agree)
    # columns: the most negative measured curvature of four runs, the most positive of two others
    far = np.array([bool(t["real"]["w"] and t["real"]["d"] and abs(t["real"]["d"]["xbar"] - t["real"]["w"]["xbar"]) > 45) for t in T])
    order = [k for k in np.argsort(c2["real"]) if ok[k] and far[k]]             # columns: well-streaked steps only
    pick, seen = [], set()
    for k in order:
        if rows[k]["run"] not in seen and len(pick) < 4:
            pick.append(k); seen.add(rows[k]["run"])
    for k in order[::-1]:
        if rows[k]["run"] not in seen and len(pick) < 6:
            pick.append(k); seen.add(rows[k]["run"])
    iw = 1.72
    ih = iw * 160 / 300
    gx, gy, left, top, right = 0.05, 0.06, 1.0, 1.6, 2.9
    W = left + len(pick) * iw + (len(pick) - 1) * gx + right
    H = top + 3 * ih + 2 * gy + 0.45
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    fig.text(fx(0.3), fy(H - 0.3), "The witness's low-energy end: measured against model", fontsize=13, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.52),
             "Lines: the time centroid of each energy row, fitted with a parabola, for the witness band (orange) and the drive band (white). "
             "Images are oriented with the drive to the right.\n"
             "Curvature > 0: the witness's low-energy end curls back toward the drive (a hook). Columns 1–4: among well-streaked steps, those with the most negative "
             "measured curvature of four runs; 5–6: the most positive of two others.", fontsize=8, color=MUTED, va="top", linespacing=1.4)
    for j, k in enumerate(pick):
        x = left + j * (iw + gx)
        o = T[k]["o"]
        vmax = float(np.percentile(C["real"][k], 99.7))
        fig.text(fx(x + iw / 2), fy(H - top + 0.05), f"run {rows[k]['run']}, scan {rows[k]['scan_deg']:+.2f}°", fontsize=7.5, color=MUTED,
                 ha="center", va="bottom")
        for r, src in enumerate(("real", "cnf", "bmad")):
            ax = fig.add_axes([fx(x), fy(H - top - (r + 1) * ih - r * gy), fx(iw), fy(ih)])
            im = C[src][k]
            nx = im.shape[1]
            show(ax, im[:, ::-1] if o < 0 else im, vmax)
            for b, col in (("w", ORANGE), ("d", "white")):
                f = T[k][src][b]
                if f is None:
                    continue
                yy = np.linspace(f["y"].min(), f["y"].max(), 60)
                v = (yy - f["ybar"]) / f["sy"]
                xx = f["c"][0] + f["c"][1] * v + f["c"][2] * v ** 2
                ax.plot((nx - 1 - xx) if o < 0 else xx, yy, color=col, lw=1.1, alpha=0.95)
            ax.set_xlim(0, nx - 1); ax.set_ylim(0, im.shape[0] - 1)
            tv_tag(ax, T[k][src]["c2w"], "curvature")
    for r, lab in enumerate(("Measured", "Surrogate", "Bmad")):
        fig.text(fx(left - 0.1), fy(H - top - (r + 0.5) * ih - r * gy), lab, fontsize=8.5, ha="right", va="center",
                 fontweight="bold" if r == 0 else "normal", color=BLUE if r == 1 else INK)
    ah = fig.add_axes([fx(W - right + 0.55), fy(0.62), fx(right - 0.8), fy(3 * ih + 2 * gy - 0.3)])
    bins = np.linspace(-12, 16, 43)
    for s, col, lab in (("real", MUTED, "measured"), ("cnf", BLUE, "surrogate"), ("bmad", INK, "Bmad")):
        v = np.clip(c2[s][ok], bins[0], bins[-1])
        if s == "real":
            ah.hist(v, bins, color=col, alpha=0.35, label=f"{lab}: median {stats[s]['median_w']:+.2f}")
        else:
            ah.hist(v, bins, histtype="step", color=col, lw=1.3, label=f"{lab}: median {stats[s]['median_w']:+.2f}")
    ah.axvline(0, color=FAINT, lw=0.8)
    ah.set_xlabel("witness curvature (image)", fontsize=8.5)
    ah.set_yticks([]); ah.spines["left"].set_visible(False)
    ah.set_ylim(0, 1.75 * ah.get_ylim()[1])
    ah.legend(fontsize=7.5, loc="upper right", title=f"all {int(ok.sum())} steps with two clear bands", title_fontsize=7.8)
    save(fig, "witness_ridges", copy)


CHAIN = [("BL11356", "after BC11"), ("ENDL2F", "end of L2"), ("BL14888", "after BC14"), ("ENDL3F_2", "end of L3"), ("XTCAVF", "at the XTCAV")]
VARIANTS = [("ref", "Reference\n(the reduced fit's state)"), ("bc20csroff", "Coherent radiation\noff in BC20"),
            ("srwakeoff", "All short-range\nwakes off")]


def load_cloud(path):
    from pmd_beamphysics import ParticleGroup
    P = ParticleGroup(str(path))
    w = np.asarray(P.weight, float)
    drive = w == w.max()
    z = np.asarray(P.z, float)
    E = np.sqrt(np.asarray(P.px, float) ** 2 + np.asarray(P.py, float) ** 2 + np.asarray(P.pz, float) ** 2 + 0.51099895e6 ** 2)
    return z, E, w, drive


def fig_witness_chain(copy, example=("16023", 46)):
    fig, axes = plt.subplots(len(VARIANTS), len(CHAIN), figsize=(2.75 * len(CHAIN) + 1.3, 2.35 * len(VARIANTS) + 1.2))
    for r, (tag, vlab) in enumerate(VARIANTS):
        pdir = DATA / f"s2e_efb_toggle_E331_{tag}"
        pr = json.loads((pdir / "probe.json").read_text())
        idx = next(q["idx"] for q in pr["rows"] if q["run"] == example[0] and q["step"] == example[1])
        for c, (ele, elab) in enumerate(CHAIN):
            ax = axes[r, c]
            z, E, w, drive = load_cloud(pdir / f"sample_{idx:05d}_{ele}.h5")
            zw, Ew, ww = z[~drive], E[~drive], w[~drive]
            zc = 1e6 * (zw - np.average(zw, weights=ww))
            de = 100 * (Ew / np.average(Ew, weights=ww) - 1)
            sz = float(np.sqrt(np.average(zc ** 2, weights=ww)))
            zl = np.percentile(zc, [0.5, 99.5]); dl = np.percentile(de, [0.5, 99.5])
            zl = (zl[0] - 0.15 * np.ptp(zl), zl[1] + 0.15 * np.ptp(zl)); dl = (dl[0] - 0.15 * np.ptp(dl), dl[1] + 0.3 * np.ptp(dl))
            Hh, xe, ye = np.histogram2d(zc, de, 110, range=[zl, dl])
            ax.imshow(np.log1p(ndimage.gaussian_filter(Hh, 0.5)).T, origin="lower", aspect="auto", cmap=CM_INK,
                      extent=[zl[0], zl[1], dl[0], dl[1]], interpolation="antialiased")
            ax.text(0.04, 0.96, f"σz {sz:.0f} µm", transform=ax.transAxes, fontsize=7.8, va="top", color=INK)
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(elab, fontsize=9.5, fontweight="bold", loc="left")
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("z − witness mean [µm]", fontsize=8)
            if c == 0:
                ax.set_ylabel(vlab + "\n\nenergy − mean [%]", fontsize=8.2, color=INK, linespacing=1.2)
    fig.suptitle("The witness's z–energy distribution along the machine (Bmad, one scan step)", x=0.03, y=0.985, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.948, f"Run {example[0]}, step {example[1]}: the step with the most negative measured witness curvature. Witness particles only; "
             "head to the right. Each panel has its own axes.", fontsize=8.2, color=MUTED, ha="left", va="top")
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.075, top=0.885, wspace=0.24, hspace=0.2)
    save(fig, "witness_chain", copy)


def fig_energy_profiles(copy):
    J, C = load_main()
    px_z, px_e = px_scales(J)
    rows = J["rows"]
    steps = [("16032", 23), ("16023", 39), ("16033", 46)]
    share = {s: [] for s in ("real", "cnf", "bmad")}
    for k in range(len(rows)):
        cut = split_row(C["real"][k])
        if cut is None:
            continue
        for s in share:
            share[s].append(float(C[s][k][cut + 1:].sum() / C[s][k].sum()))
    med = {s: float(np.median(v)) for s, v in share.items()}
    (OUT / "energy_profiles.json").write_text(json.dumps({"n": len(share["real"]), "median_upper_band_share": med}, indent=1))
    print("upper-band light share, medians over", len(share["real"]), "steps:", med)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5), gridspec_kw={"width_ratios": [1, 1, 1, 0.85]})
    for j, (run, step) in enumerate(steps):
        ax = axes[j]
        k = next(i for i, q in enumerate(rows) if q["run"] == run and q["step"] == step)
        real = C["real"][k]
        yb = float((real.sum(1) * np.arange(real.shape[0])).sum() / real.sum())
        e = (np.arange(real.shape[0]) - yb) * px_e
        cut = split_row(real)
        for s, col, lab in (("real", MUTED, "measured"), ("cnf", BLUE, "surrogate"), ("bmad", INK, "Bmad")):
            p = C[s][k].sum(1) / px_e * 1e3
            if s == "real":
                ax.fill_between(e, p, color=col, alpha=0.3, lw=0, label=lab)
            else:
                ax.plot(e, p, color=col, lw=1.3, label=lab)
        if cut is not None:
            ax.axvline((cut + 0.5 - yb) * px_e, color=FAINT, lw=0.8, ls="--")
            sh = {s: float(C[s][k][cut + 1:].sum() / C[s][k].sum()) for s in share}
            ax.text(0.03, 0.97, f"light in the drive band\nmeasured {sh['real']:.2f}\nsurrogate {sh['cnf']:.2f}\nBmad {sh['bmad']:.2f}",
                    transform=ax.transAxes, fontsize=7.6, va="top", linespacing=1.35)
        ax.set_title(f"Run {run}, scan {rows[k]['scan_deg']:+.2f}°", fontsize=9.5, fontweight="bold", loc="left")
        ax.set_xlabel("energy − image centroid [MeV, approximate]", fontsize=8.2)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
        if j == 0:
            ax.legend(fontsize=7.8, loc="upper right")
    ax = axes[3]
    bins = np.linspace(0.45, 0.9, 31)
    for s, col, lab in (("real", MUTED, "measured"), ("cnf", BLUE, "surrogate"), ("bmad", INK, "Bmad")):
        if s == "real":
            ax.hist(share[s], bins, color=col, alpha=0.35, label=f"{lab}: {med[s]:.2f}")
        else:
            ax.hist(share[s], bins, histtype="step", color=col, lw=1.3, label=f"{lab}: {med[s]:.2f}")
    ax.set_title("All fitted steps", fontsize=9.5, fontweight="bold", loc="left")
    ax.set_xlabel("share of the light in the drive band", fontsize=8.2)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 1.6 * ax.get_ylim()[1])
    ax.legend(fontsize=7.6, loc="upper left", title="median", title_fontsize=7.6)
    fig.suptitle("Energy projections of the screen images: how the light divides between the bunches", x=0.02, y=0.985, ha="left",
                 fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.15, top=0.83, wspace=0.12)
    save(fig, "energy_profiles", copy)


def fig_scan_trends(copy):
    J, _ = load_main()
    px_z, _ = px_scales(J)
    sc = json.loads((DATA / J["probe"] / "score.json").read_text())["rows"]
    runs = list(dict.fromkeys(r["run"] for r in sc))
    fig, axes = plt.subplots(3, len(runs), figsize=(1.32 * len(runs) + 0.9, 6.3), sharey="row")
    quant = [("separation on the screen\n[bunch µm]", lambda r, s: {"real": r["sep_meas_um"], "cnf": r["sep_cnf_fit"], "bmad": r["sep_bmad_fit"]}[s]),
             ("witness band width\n[bunch µm]", lambda r, s: px_z * r[{"real": "band_xrms_real", "cnf": "band_xrms_cnf_fit", "bmad": "band_xrms_bmad_fit"}[s]][0]),
             ("drive band width\n[bunch µm]", lambda r, s: px_z * r[{"real": "band_xrms_real", "cnf": "band_xrms_cnf_fit", "bmad": "band_xrms_bmad_fit"}[s]][1])]
    for c, run in enumerate(runs):
        R = sorted((r for r in sc if r["run"] == run), key=lambda r: r["step"])
        x = np.array([r["scan_deg"] for r in R])
        for q, (lab, f) in enumerate(quant):
            ax = axes[q, c]
            ax.plot(x, [f(r, "real") for r in R], "o", color=MUTED, ms=2.6, alpha=0.8, label="measured")
            ax.plot(x, [f(r, "cnf") for r in R], color=BLUE, lw=1.1, label="surrogate")
            ax.plot(x, [f(r, "bmad") for r in R], color=INK, lw=1.1, label="Bmad")
            ax.tick_params(labelsize=6.5)
            ax.grid(axis="y", color=GRID, lw=0.6)
            if q == 0:
                ax.set_title(run, fontsize=8.5, fontweight="bold")
            if q == 2:
                ax.set_xlabel("scan [°]", fontsize=7.5)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
    axes[1, 0].set_ylim(0, None); axes[2, 0].set_ylim(0, None)
    axes[0, -1].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 1.52), ncol=3)
    fig.suptitle("Along every scan: separation and band widths, reduced fit", x=0.03, y=0.985, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.945, "Band width = rms width in time of each energy band of the image (it includes the spot size and the screen blur).", fontsize=8,
             color=MUTED, ha="left", va="top")
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.075, top=0.86, wspace=0.12, hspace=0.14)
    save(fig, "scan_trends", copy)


ALL = {"scan_gallery": fig_scan_gallery, "fit_sequence": fig_fit_sequence, "lps": fig_lps, "settings": fig_settings,
       "known_answer": fig_known_answer, "known_answer_images": fig_known_answer_images, "witness_ridges": fig_witness_ridges,
       "witness_chain": fig_witness_chain, "energy_profiles": fig_energy_profiles, "scan_trends": fig_scan_trends}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--copy", action="store_true")
    a = ap.parse_args()
    names = a.names or (list(ALL) + ["corner_16023_39", "corner_16023_46"])
    for n in names:
        if n.startswith("corner_"):
            fig_corner(n[len("corner_"):], a.copy)
        else:
            ALL[n](a.copy)


if __name__ == "__main__":
    main()
