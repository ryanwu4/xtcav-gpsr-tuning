"""Stage D3 figures and summary: does the model error depend on the machine setpoint?

Reads results/stageD3/{step_selection.json, fits/*.json, render/*.npz} (CPU only):

  error_by_setpoint.png   per-step image error (TV, mean of the two streak signs) over the whole
                          scans, x aligned at each run's real full compression, one colour per run:
                          each run fitted alone, one machine on all whole scans, one machine on
                          the windows only
  transfer.png            each run's window error: fitted alone, fitted jointly, and predicted
                          from the other two runs (only its own L1/L2 refit)
  gallery.png             real vs no fit vs joint window fit, TCAV -90 deg streak: each run's last window step
                          and its full-compression step (held out)
  progression.png         what each part of the joint window fit buys (stageD3_ablation.py): the
                          measured image on top, then the unfitted model with the fitted groups
                          (resolution, phases + scan gain, machine knobs) switched on in turn,
                          ending at the joint fit; right, each run's window error per row
  settle.png              shots after a TCAV phase flip (stageD3_settle_check.py): the streak's
                          centroid lag behind the phase readback, unstreaked shots that pass the
                          readback cuts, and example frames
  blen.png                bunch-length monitors along each scan: real BLEN after BC14 and in the FF
                          (raw counts) vs the FACET2-S2E coherent-power proxy at the neighbouring
                          markers (stageD3_blen_proxy.py), each normalized to its scan maximum
  -> results/stageD3/summary.json

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from stageD3_step_select import FLOOR_UM, RUN_COLORS  # noqa: E402

OUT = REPO / "results" / "stageD3"
FIG = OUT / "figures"
DS = {"15668": "TEST_15668", "15671": "E300_15671", "15673": "E300_15673"}
LABEL = {"15671": "15671: BC11 most compressed (L1 ≈ −26°)", "15668": "15668: BC11 middle (L1 ≈ −23.7°)",
         "15673": "15673: BC11 least compressed (L1 ≈ −20°)"}
ORDER = ("15671", "15668", "15673")   # most -> least compressed in BC11


def load(arm):
    """The arm's fit file with the lowest best-restart image loss (extra restarts live in <arm>_s<k>.json),
    with every restart's loss gathered under 'all_restarts'."""
    files = [OUT / "fits" / f"{arm}.json"] + sorted((OUT / "fits").glob(f"{arm}_s[0-9]*.json"))
    fits = [json.loads(f.read_text()) for f in files if f.exists()]
    fits = [f for f in fits if "score_full" in f]
    if not fits:
        return None
    key = lambda f: (f["held_out_fit"]["final_img_loss"] if "held_out_fit" in f
                     else min(x["final_img_loss"] for x in f.get("fits", [{"final_img_loss": 0.0}])))
    best = min(fits, key=key)
    best["all_restarts"] = [x["final_img_loss"] for f in fits for x in f.get("fits", [])]
    return best


def per_step(fit, run):
    """(steps, TV mean over signs, floor mean over signs) of one run in a fit's full-scan score."""
    sc = fit["score_full"]
    tv = np.asarray(sc["per_image_tv"]).mean(0)
    fl = np.nanmean(np.asarray(sc["floors"]), 0)
    rows = [i for i, q in enumerate(sc["meta"]) if q["run"] == run]
    return np.array([sc["meta"][i]["step"] for i in rows]), tv[rows], fl[rows]


def single_full(run):
    return load(f"S{run}_full")


def figure_error(sel):
    """Per-step image error over the whole scans, on an axis aligned at each run's full compression on
    the screen (x = L2 phase past the real separation minimum). Triangles: where the real BC14 monitor
    peaks (bunch shortest after BC14)."""
    real = real_blen()
    panels = [("each run fitted alone on its whole scan", single_full),
              ("one machine fitted to all three whole scans", lambda r: load("J_full")),
              ("one machine fitted to the windows only", lambda r: load("J_win"))]
    panels = [(t, f) for t, f in panels if any(f(r) is not None for r in ORDER)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 4.7), sharey=True, squeeze=False)
    for ax, (title, getter) in zip(axes[0], panels):
        for r in ORDER:
            fit = getter(r)
            if fit is None:
                continue
            steps, tv, fl = per_step(fit, r)
            s = sel[DS[r]]
            x = 0.25 * (steps - s["i_min"])
            keep = np.asarray(s["keep"])[steps]
            c = RUN_COLORS[DS[r]]
            ax.plot(x, tv, "-", color=c, lw=1.0, alpha=0.6)
            ax.plot(x[keep], tv[keep], "o", color=c, ms=5.0, label=LABEL[r])
            ax.plot(x[~keep], tv[~keep], "o", mfc="white", mec=c, ms=5.0)
            pk = 0.25 * (int(np.nanargmax(real[DS[r]]["BC14"])) - s["i_min"])
            ax.plot(pk, 1.52, "v", color=c, ms=8)
        ax.axvline(0, color="#6B7689", lw=0.8, ls="--")
        ax.text(0.08, 0.36, "screen: full\ncompression", color="#6B7689", fontsize=7.5)
        ax.text(-6.9, 1.555, "▼ bunch shortest after BC14 (real monitor)", color="#6B7689", fontsize=7.5)
        ax.set_ylim(0.3, 1.62)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("L2 phase past full compression on the screen [deg]")
    axes[0, 0].set_ylabel("image error (TV, 0 = identical, 2 = disjoint)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.5, frameon=False,
               title="filled = window steps; open = outside the window (fitted in the left and middle "
                     "panels, held out in the right panel)", title_fontsize=8.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(FIG / "error_by_setpoint.png", dpi=140)
    plt.close(fig)


def window_tv(fit, run, sel, key="score_full"):
    steps, tv, _ = per_step(fit, run)
    keep = np.asarray(sel[DS[run]]["keep"])[steps]
    return float(tv[keep].mean())


def figure_transfer(sel, summary):
    arms = (("no fit", "N_full"), ("fitted alone", "S{r}_win"), ("fitted jointly", "J_win"),
            ("fitted jointly, own L2 gain per run", "J_win_g"), ("predicted from the other two", "LORO{r}"),
            ("predicted from the other two, own L2 gain", "LOROg{r}"))
    style = {"no fit": ("#B8BEC9", None), "fitted alone": ("#6B7689", None),
             "fitted jointly": ("#2a78d6", None), "fitted jointly, own L2 gain per run": ("#2a78d6", "///"),
             "predicted from the other two": ("#eb6834", None),
             "predicted from the other two, own L2 gain": ("#eb6834", "///")}
    rows = []
    for r in ORDER:
        vals = {}
        for name, arm in arms:
            f = load(arm.format(r=r))
            if f is not None:
                vals[name] = window_tv(f, r, sel)
        rows.append((r, vals))
    summary["window_tv"] = {r: v for r, v in rows}
    names = [n for n, _ in arms if any(n in v for _, v in rows)]
    fig, ax = plt.subplots(figsize=(10.0, 4.3))
    w = 0.84 / len(names)
    for k, n in enumerate(names):
        c, hatch = style[n]
        x = [i + (k - (len(names) - 1) / 2) * w for i, (r, v) in enumerate(rows) if n in v]
        y = [v[n] for r, v in rows if n in v]
        ax.bar(x, y, w * 0.9, color="white" if hatch else c, edgecolor=c, hatch=hatch, lw=1.2, label=n)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.01, f"{yi:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([LABEL[r] for r, _ in rows], fontsize=8.5)
    ax.set_ylabel("mean image error in the window (TV)")
    ax.set_ylim(0, 1.3 * max(max(v.values()) for _, v in rows if v))
    ax.legend(fontsize=7.5, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG / "transfer.png", dpi=140)
    plt.close(fig)


TARGETS = {"15668": "results/stageD3/15668/targets_rowref_clean.npz",
           "15671": "results/stageD3/15671/targets_rowref_clean.npz",
           "15673": "results/stageD2/15673/targets_rowref_clean.npz"}


def real_plus(run):
    """Real targets of the fit's + sign, in the fit's frame (rows flipped, signs swapped: flip1_swap1),
    i.e. the camera's TCAV -90 deg shots."""
    im = np.load(REPO / TARGETS[run])["images"]          # (step, sign[plus, neg], ny, nx)
    return np.flip(im, -2)[:, ::-1][:, 0]                 # model sign +1 = camera 'neg', flipped


def figure_gallery(sel, arms=(("N_full", "no fit"), ("J_win", "joint fit"))):
    renders = []
    for arm, lab in arms:
        p = OUT / "render" / f"{arm}.npz"
        if not p.exists():
            return
        d = np.load(p)
        renders.append((d["imgs"], json.loads(str(d["meta"])), lab))
    cols = []
    for r in ORDER:
        s = sel[DS[r]]
        cols.append((r, s["kept_steps"][-1], "last fitted step"))
        cols.append((r, s["i_min"], "full compression (not fitted)"))
    nrow = 1 + len(renders)
    fig, axes = plt.subplots(nrow, len(cols), figsize=(2.15 * len(cols), 1.0 + 1.45 * nrow))
    for j, (r, st, what) in enumerate(cols):
        real = real_plus(r)[st]
        rows = [(real, "real", None)]
        for imgs, meta, lab in renders:
            i = next(k for k, q in enumerate(meta) if q["run"] == r and q["step"] == st)
            rows.append((imgs[0, i], lab, float(np.abs(imgs[0, i] - real).sum())))
        for row, (im, lab, tv) in enumerate(rows):
            ax = axes[row, j]
            ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0,
                      vmax=np.percentile(im, 99.7))
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
            if tv is not None:
                ax.text(0.97, 0.04, f"TV {tv:.2f}", color="w", fontsize=7.5, ha="right", va="bottom",
                        transform=ax.transAxes)
        axes[0, j].set_title(f"{r}, scan {0.25 * st:+.2f}°\n{what}", fontsize=7.5,
                             color=RUN_COLORS[DS[r]])
    fig.tight_layout()
    fig.savefig(FIG / "gallery.png", dpi=140)
    plt.close(fig)


STAGES = ("none", "blur", "phase", "blur+phase", "knobs", "blur+knobs", "phase+knobs",
          "blur+phase+knobs")
GROUP_HEAD = (("knobs", "Machine\nknobs\n(31)"), ("phase", "L1, L2 phases\n+ scan gain\n(7)"),
              ("blur", "Image\nblur\n(2)"))
INK, MUTED, FAINT, BAND = "#22262E", "#6B7280", "#C9CDD4", "#F1F2F5"


def figure_progression(sel):
    """Measured image on top; below, the unfitted model with the joint fit's parameter groups
    switched on (no refitting), ordered from none to all; right, each run's window error."""
    pj, pn = OUT / "ablation.json", OUT / "render" / "ablation.npz"
    if not (pj.exists() and pn.exists()):
        return
    ab = json.loads(pj.read_text())
    rn = np.load(pn)
    meta, keep = ab["meta"], list(rn["keep"])
    tv = {k: np.asarray(v["per_image_tv"]) for k, v in ab["combos"].items()}
    floors = np.asarray(ab["floors"])
    win = {r: [i for i, q in enumerate(meta) if q["run"] == r and q["step"] in sel[DS[r]]["kept_steps"]]
           for r in ORDER}
    # one typical fitted step per run: final-fit -90 deg streak error closest to the run's window median
    final = tv[STAGES[-1]][0]
    show = {r: min(win[r], key=lambda i: abs(final[i] - np.median(final[win[r]]))) for r in ORDER}

    W, img_w = 11.5, 1.62
    img_h = img_w * 160 / 300
    gap_x, gap_y = 0.07, 0.07
    x_mat, w_mat = 0.30, 3.05
    u0, u1 = -1.45, 3.0                                        # matrix x units: labels < 0, dots at 0.5/1.5/2.5
    ux = lambda u: x_mat + (u - u0) / (u1 - u0) * w_mat
    x_img = x_mat + w_mat + 0.18
    x_dot = x_img + 3 * img_w + 2 * gap_x + 0.42
    w_dot = W - x_dot - 0.30
    top_title, head, obj_gap, knob_gap, bottom = 1.22, 0.62, 0.34, 0.16, 0.62
    H = top_title + head + img_h + obj_gap + 8 * img_h + 7 * gap_y + knob_gap + bottom
    y_obj = H - top_title - head - img_h                       # bottom edge of the objective row
    y_rows = []
    y = y_obj - obj_gap
    for k in range(8):
        y -= img_h
        y_rows.append(y)
        y -= gap_y + (knob_gap if k == 3 else 0.0)
    fig = plt.figure(figsize=(W, H), facecolor="white")
    fx = lambda x: x / W
    fy = lambda y: y / H

    for yb in (y_obj, y_rows[-1]):                             # tinted bands: objective and final fit
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (fx(0.12), fy(yb - 0.05)), fx(W - 0.24), fy(img_h + 0.10), boxstyle="round,pad=0,rounding_size=0.006",
            transform=fig.transFigure, facecolor=BAND, edgecolor="none", zorder=-1))

    fig.text(fx(0.30), fy(H - 0.30), "What each part of the joint fit contributes", fontsize=13.5,
             fontweight="bold", color=INK, va="center")
    fig.text(fx(0.30), fy(H - 0.56), "One model fitted to all three scans at once. Each row starts from the unfitted "
             "model and switches the marked parameter groups to their fitted values, with nothing refitted:\n"
             "all 8 combinations, ordered by mean error. Images: one typical fitted step per run, TCAV −90° "
             "streak, time horizontal and energy vertical,\ncolour scale set by the measured image. "
             "TV in each panel = image error at that step (0 = identical, 2 = no overlap).",
             fontsize=8.6, color=MUTED, va="top", linespacing=1.45)

    # parameter-group matrix
    am = fig.add_axes([fx(x_mat), fy(y_rows[-1]), fx(w_mat), fy(y_obj + img_h - y_rows[-1])])
    am.set_xlim(u0, u1); am.set_ylim(y_rows[-1], y_obj + img_h); am.axis("off"); am.set_facecolor("none")
    for c, (g, lab) in enumerate(GROUP_HEAD):
        fig.text(fx(ux(c + 0.5)), fy(y_obj + img_h + 0.10), lab, ha="center",
                 va="bottom", fontsize=7.6, color=INK, linespacing=1.15)
    am.text(-0.2, y_obj + img_h / 2, "Measured", ha="right", va="center", fontsize=9.5,
            fontweight="bold", color=INK)
    am.text(1.5, y_obj + img_h / 2, "the fit target:\nshot-averaged\nscreen image", ha="center", va="center",
            fontsize=7.8, color=MUTED, linespacing=1.2)
    for k, name in enumerate(STAGES):
        yc = y_rows[k] + img_h / 2
        on = set(ab["combos"][name]["on"])
        am.plot([0.5, 2.5], [yc, yc], color=FAINT, lw=1.0, zorder=1)
        for c, (g, _) in enumerate(GROUP_HEAD):
            am.scatter([c + 0.5], [yc], s=58, zorder=2, linewidths=1.2,
                       facecolor=INK if g in on else "white", edgecolor=INK if g in on else FAINT)
    am.text(-0.2, y_rows[0] + img_h / 2, "No fit", ha="right", va="center", fontsize=9, color=MUTED)
    am.text(-0.2, y_rows[-1] + img_h / 2, "Final fit", ha="right", va="center", fontsize=9.5,
            fontweight="bold", color=INK)

    # image grid
    for j, r in enumerate(ORDER):
        i = show[r]
        st = meta[i]["step"]
        real = real_plus(r)[st]
        vmax = float(np.percentile(real, 99.7))
        x = x_img + j * (img_w + gap_x)
        fig.text(fx(x + img_w / 2), fy(y_obj + img_h + 0.36), r, ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=RUN_COLORS[DS[r]])
        fig.text(fx(x + img_w / 2), fy(y_obj + img_h + 0.10),
                 f"BC11 {('most compressed', 'middle', 'least compressed')[j]}\nscan {0.25 * st:+.2f}°, "
                 f"fitted step", ha="center", va="bottom", fontsize=7.6, color=MUTED, linespacing=1.15)
        rows = [(y_obj, real, None, f"noise at this step {floors[0, i]:.2f}")]
        kk = keep.index(i)
        rows += [(y_rows[k], rn[name][0, kk].astype(np.float32), tv[name][0, i], None)
                 for k, name in enumerate(STAGES)]
        for yb, im, err, note in rows:
            ax = fig.add_axes([fx(x), fy(yb), fx(img_w), fy(img_h)])
            ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax,
                      interpolation="antialiased")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            txt = f"TV {err:.2f}" if err is not None else note
            ax.text(0.965, 0.07, txt, color="white", fontsize=7.4, ha="right", va="bottom",
                    transform=ax.transAxes, fontweight="bold" if err is not None else "normal")

    # window error per row
    ad = fig.add_axes([fx(x_dot), fy(y_rows[-1]), fx(w_dot), fy(y_rows[0] + img_h - y_rows[-1])])
    ad.set_ylim(y_rows[-1], y_rows[0] + img_h); ad.set_xlim(0.0, 1.42); ad.set_facecolor("none")
    for sp in ("top", "right", "left"):
        ad.spines[sp].set_visible(False)
    ad.spines["bottom"].set_color(FAINT)
    ad.set_yticks([]); ad.tick_params(axis="x", colors=MUTED, labelsize=8, length=3, color=FAINT)
    ad.set_xticks([0, 0.5, 1.0])
    for xv in (0.5, 1.0):
        ad.axvline(xv, color="#E6E8EC", lw=0.8, zorder=0)
    fl = [np.nanmean(floors[:, win[r]]) for r in ORDER]
    ad.axvspan(0, max(fl), color="#E3E6EA", lw=0, zorder=0)
    ad.text(max(fl) / 2, y_rows[0] + img_h * 0.97, "noise\nfloor", ha="center", va="top", fontsize=7,
            color=MUTED, linespacing=1.05)
    yc = [y_rows[k] + img_h / 2 for k in range(8)]
    for j, r in enumerate(ORDER):                              # small vertical offsets keep ties visible
        e = [tv[name][:, win[r]].mean() for name in STAGES]
        ad.scatter(e, [y + 0.11 * (1 - j) for y in yc], s=46, color=RUN_COLORS[DS[r]], edgecolor="white",
                   linewidths=1.4, zorder=3)
    e_last = {r: tv[STAGES[-1]][:, win[r]].mean() for r in ORDER}
    ad.text(min(e_last.values()) - 0.06, yc[-1], f"{min(e_last.values()):.2f}–{max(e_last.values()):.2f}",
            ha="right", va="center", fontsize=8, fontweight="bold", color=INK)
    e_first = {r: tv[STAGES[0]][:, win[r]].mean() for r in ORDER}
    ad.text(min(e_first.values()) - 0.06, yc[0], f"{min(e_first.values()):.2f}–{max(e_first.values()):.2f}",
            ha="right", va="center", fontsize=8, color=MUTED)
    ad.set_xlabel("image error (TV)\n0 = identical, 2 = no overlap", fontsize=8, color=MUTED, labelpad=4)
    fig.text(fx(x_dot), fy(y_obj + img_h + 0.36), "Error over all fitted steps", ha="left", va="bottom",
             fontsize=10, fontweight="bold", color=INK)
    fig.text(fx(x_dot), fy(y_obj + img_h + 0.10), "mean over each run's window,\nboth streak directions",
             ha="left", va="bottom", fontsize=7.6, color=MUTED, linespacing=1.15)
    for j, r in enumerate(ORDER):
        yl = y_obj + img_h * (0.78 - 0.28 * j)
        fig.text(fx(x_dot + 0.05), fy(yl), "●", color=RUN_COLORS[DS[r]], fontsize=10, va="center")
        fig.text(fx(x_dot + 0.25), fy(yl), r, color=INK, fontsize=8.5, va="center")
    fig.savefig(FIG / "progression.png", dpi=200, facecolor="white")
    plt.close(fig)


def figure_settle():
    """Left: the streak centroid's lag behind the TCAV phase readback after a flip. Middle: each kept
    shot's streak width against its target's median. Right: unstreaked shots vs typical ones."""
    p = OUT / "settle_check.npz"
    if not p.exists():
        return
    d = np.load(p)
    C = {c: i for i, c in enumerate(d["columns"])}
    runs = [(r, DS[r]) for r in ORDER if DS[r] in d.files]
    fig = plt.figure(figsize=(13.5, 4.4), facecolor="white")
    gs = fig.add_gridspec(2, 5, width_ratios=[1.25, 1.25, 0.55, 0.55, 0.55], wspace=0.36, hspace=0.12,
                          left=0.055, right=0.985, top=0.78, bottom=0.13)
    ax1, ax2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    edges = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10])
    for r, ds in runs:
        a = d[ds]
        since, kept, sg, dcx, dph, rel = (a[:, C[k]] for k in ("t_since", "kept", "sign", "dcx", "dphase", "rel_rms"))
        k = kept == 1
        behind = -dcx / np.where(sg == 0, -1219.0 / 30.5, 1182.0 / 30.5)   # dedicated TCAV cal, px per deg
        mid, lag, err, rb = [], [], [], []
        rng = np.random.default_rng(0)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = k & (since >= lo) & (since < hi) & np.isfinite(behind) & (rel >= 0.6)
            if m.sum() >= 5:
                boot = [np.median(rng.choice(behind[m], m.sum())) for _ in range(400)]
                mid.append(0.5 * (lo + hi)); lag.append(np.median(behind[m])); rb.append(-np.median(dph[m]))
                err.append([lag[-1] - np.percentile(boot, 16), np.percentile(boot, 84) - lag[-1]])
        x_off = 0.06 * (ORDER.index(r) - 1)
        ax1.errorbar(np.array(mid) + x_off, lag, yerr=np.array(err).T, fmt="o-", color=RUN_COLORS[ds], lw=1.6,
                     ms=4.5, elinewidth=1.0, capsize=0, label=f"{r}: beam (screen centroid)")
        ax1.plot(mid, rb, ":", color=RUN_COLORS[ds], lw=1.2, alpha=0.8)
        ax2.scatter(since[k], rel[k], s=5, color=RUN_COLORS[ds], alpha=0.35, lw=0)
        u = k & (rel < 0.6)
        ax2.scatter(since[u], rel[u], s=34, facecolor="white", edgecolor=RUN_COLORS[ds], lw=1.4, zorder=3)
    ax1.plot([], [], ":", color=MUTED, label="phase readback, same shots (dotted)")
    ax1.axhline(0, color=FAINT, lw=0.8)
    ax1.set_xlim(0, 10); ax1.set_xlabel("time since the phase readback finished slewing [s]", fontsize=8.5)
    ax1.set_ylabel("TCAV phase behind its settled value [deg]", fontsize=8.5)
    ax1.set_title("The beam's TCAV phase lags the readback\nfor ~2–3 s after a flip", fontsize=10, loc="left",
                  color=INK)
    ax1.legend(fontsize=7, frameon=False, loc="upper right")
    ax2.axhline(0.6, color=MUTED, lw=0.8, ls="--")
    ax2.text(9.9, 0.63, "unstreaked below 0.6×", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 1.8)
    ax2.set_xlabel("time since the phase readback finished slewing [s]", fontsize=8.5)
    ax2.set_ylabel("streak width / its target's median", fontsize=8.5)
    ax2.set_title("Unstreaked shots (circles) pass the\nreadback cuts, mostly < 0.7 s after a flip", fontsize=10,
                  loc="left", color=INK)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    if "examples_15673" in d.files:
        ex, em = d["examples_15673"], json.loads(str(d["examples_meta"]))
        for j in range(min(3, len(em))):
            for row in (0, 1):
                ax = fig.add_subplot(gs[row, 2 + j])
                im = ex[2 * j + row][30:270, 40:430]
                ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=np.percentile(im, 99.8))
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if row == 0:
                    ax.set_title(f"scan {0.25 * (em[j]['step'] - 1):+.2f}°, {em[j]['sign']}90° streak\n"
                                 f"{em[j]['t_since']:.1f} s after the flip",
                                 fontsize=7.5, color=MUTED)
                if j == 0:
                    ax.set_ylabel("kept, unstreaked" if row == 0 else "typical, same scan step", fontsize=8)
        fig.text(0.60, 0.955, "15673 examples: phase readback 90.0°, full amplitude in all six", fontsize=10,
                 color=INK)
    fig.savefig(FIG / "settle.png", dpi=170, facecolor="white")
    plt.close(fig)


XTCAV = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis")
BLEN_PV = {"BC11": ("BSA_List_S11", "BLEN_LI11_359_BRAW"), "BC14": ("BSA_List_S14", "BLEN_LI14_888_BRAW"),
           "FF": ("BSA_List_S20", "BLEN_LI20_3014_BRAW")}
BLEN_MARKER = {"BC11": "ENDBC11_2", "BC14": "ENDBC14_2", "FF": "MFFF"}
BLEN_SIM = {"E300_15671": "E300_15671_l2ref-38.00", "TEST_15668": "TEST_15668_l2ref-40.35",
            "E300_15673": "E300_15673_l2ref-38.00"}     # the July sims the step selection used


def real_blen():
    """Per-step medians of the three BLEN monitors (cached: the DAQ .mat files are slow to read)."""
    cache = OUT / "blen_real.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import scipy.io as sio
    out = {}
    for ds in DS.values():
        d = sio.loadmat(str(XTCAV / ds / f"{ds}.mat"), simplify_cells=True)["data_struct"]
        sc = d["scalars"]
        st = np.asarray(sc["steps"], int)
        out[ds] = {k: [float(np.nanmedian(np.asarray(sc[g][pv], float)[st == s])) for s in np.unique(st)]
                   for k, (g, pv) in BLEN_PV.items()}
        r = sc["BSA_List_S11RF"]
        l1 = np.nanmean([np.asarray(r["KLYS_LI11_11_FB_FAST_PACT"], float),
                         np.asarray(r["KLYS_LI11_21_FB_FAST_PACT"], float)], 0)
        out[ds]["L1_readback"] = [float(np.nanmedian(l1[st == s])) for s in np.unique(st)]
    cache.write_text(json.dumps(out, indent=1))
    return out


def figure_blen(sel, summary, proxy="int_lambda2_per_mm"):
    real = real_blen()
    mons = ("BC14",)   # the FF pyrometer barely moves along any real scan, so its shape says nothing
    fig, axes = plt.subplots(len(mons), 3, figsize=(13.0, 3.9 * len(mons)), sharex=True, sharey="row",
                             squeeze=False)
    out = {}
    for j, r in enumerate(ORDER):
        ds = DS[r]
        s = sel[ds]
        p = OUT / "blen_proxy" / f"{BLEN_SIM[ds]}.json"
        sim = json.loads(p.read_text()) if p.exists() else None
        scan = 0.25 * np.arange(len(s["real_plus"]))
        kept = s["kept_steps"]
        out[r] = {}
        for i, mon in enumerate(mons):
            ax = axes[i, j]
            ax.axvspan(scan[kept[0]] - 0.12, scan[kept[-1]] + 0.12, color="#1baf7a", alpha=0.12, lw=0)
            y = np.asarray(real[ds][mon])
            ax.plot(scan, y / np.nanmax(y), "o-", color="#2a78d6", ms=3.5, lw=1.2, label="real monitor")
            ax.axvline(scan[s["i_min"]], color="#2a78d6", ls="--", lw=0.9)
            out[r][f"real_{mon}_peak_deg"] = float(scan[int(np.nanargmax(y))])
            if sim is not None:
                st = sorted(int(k) for k in sim["steps"])
                xs = np.array([sim["steps"][str(k)]["scan_deg"] for k in st]) - s["delta_deg"]["plus"]
                v = np.array([sim["steps"][str(k)][BLEN_MARKER[mon]][proxy] for k in st])
                ax.plot(xs, v / v.max(), "s-", color="#eb6834", ms=3.0, lw=1.2, label="simulation (aligned)")
                out[r][f"sim_{mon}_peak_deg"] = float(xs[int(np.argmax(v))])
            if i == 0:
                ax.set_title(LABEL[r], fontsize=10, color=RUN_COLORS[ds])
            if i == len(mons) - 1:
                ax.set_xlabel("L2 phase scan value [deg]")
        axes[0, j].text(scan[s["i_min"]] + 0.1, 0.03, "screen: full\ncompression", color="#2a78d6", fontsize=7.5,
                        va="bottom")
    axes[0, 0].set_ylabel("bunch-length signal after BC14\n(signal / scan max)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    for ax in axes.flat:
        ax.set_ylim(0, 1.08)
    fig.text(0.5, 0.01, "real: raw BLEN counts (higher = shorter bunch).  simulation: coherent-power proxy "
             "∫λ(z)² dz of the FACET2-S2E beam at the monitor, shifted in L2 as in the step selection.  "
             "green = fit window", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "blen.png", dpi=140)
    plt.close(fig)
    summary["blen_peaks"] = out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    sel = json.loads((OUT / "step_selection.json").read_text())
    summary = {}
    figure_error(sel)
    figure_transfer(sel, summary)
    figure_gallery(sel)
    figure_progression(sel)
    figure_settle()
    figure_blen(sel, summary)
    arms = (("J_win", "J_full", "J_win_drift", "J_win_g") + tuple(f"LORO{r}" for r in ORDER)
            + tuple(f"LOROg{r}" for r in ORDER)
            + tuple(f"S{r}_{m}" for r in ORDER for m in ("win", "full")))
    for arm in arms:
        f = load(arm)
        if f is None:
            continue
        b = min(f["fits"], key=lambda x: x["final_img_loss"])
        summary[arm] = {"img": b["final_img_loss"], "l2_gain": b["l2_gain"], "per_run": b["per_run"],
                        "walls": b["walls"], "blur_px": b["blur_px"], "restarts": f["all_restarts"],
                        "delta_phys": b["delta_phys"]}
        if "held_out_fit" in f:
            h = f["held_out_fit"]
            summary[arm]["held_out"] = {"run": f["held_out"], "img_before_refit": h["img_before_refit"],
                                        "img_after_refit": h["final_img_loss"], "per_run": h["per_run"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: (v if "img" not in v else {kk: v[kk] for kk in ("img", "l2_gain", "walls")})
                      for k, v in summary.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
