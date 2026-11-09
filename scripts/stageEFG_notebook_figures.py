"""Notebook figures for the Stage E-G write-up (lab-notebook/claude/drafts/2026-11-08_gpsr-stageEFG-e331-mfff.md).

  render   GPU renders, cached in results/stageG/notebook/renders.npz:
           - gallery: measured vs fitted images of the joint E300 + E331 fits (separate states, variant B) at the middle
             fitted-window step of E331 16022 / 16029 and E300 15673, plus 'no fit' (the from-scratch MFFF model's prior
             state at the nominal streak) and the Stage E fit before the L2 anchor fix;
           - bmad: measured / surrogate / Bmad images at the same steps for the three Bmad-checked E331 fits.
  figures  every PNG from the cache and the fit / probe JSONs (CPU only).

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageEFG_notebook_figures.py render
  PYTHONPATH=$PWD/src python scripts/stageEFG_notebook_figures.py figures
-> results/stageG/notebook/*.png
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "notebook"
FITS = REPO / "results" / "stageE" / "fits"
DATA = REPO / "data"
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
MFFF_ROOT = TB / ".worktrees" / "stageG_mfff"
OLD_ROOT = TB                     # XTCAVF-frame bundles (models/ in this repo); only the MFFF models need the worktree

FRAMES = [("E331", "16022"), ("E331", "16029"), ("E300", "15673")]
# gallery rows: (label, fit json stem, state, nominal streak)
GALLERY = [
    ("Stage E fit\nwidebox model,\nbefore the L2 anchor fix", "E300+E331_B_v2", "fitted", False),
    ("Stage F fit\nwidebox model,\nL2 anchor fixed", "E300+E331_B_F3b_vb10", "fitted", False),
    ("Stage F fit\nold-frame\nfrom-scratch model", "E300+E331_B_F3b_f_vb10", "fitted", False),
    ("Stage G fit\nBC20 fine-tuned\nMFFF model", "E300+E331_B_G_bc20_vb10", "fitted", False),
    ("Stage G fit\nfrom-scratch\nMFFF model", "E300+E331_B_G_scratch_vb10", "fitted", False),
    ("No fit\nfrom-scratch MFFF model\nat its priors", "E300+E331_B_G_scratch_vb10", "reset", True),
]
# Bmad-checked E331 fits: (label, probe dir, fitted point)
BMAD = [
    ("Stage F fit, warm-started\ncontrol, streak free", "s2e_probe_E331_fc", "fc"),
    ("Stage G fit, BC20 fine-tuned\nMFFF model, streak bounded", "s2e_probe_E331_gb", "gb"),
    ("Stage G fit, from-scratch\nMFFF model, streak bounded", "s2e_probe_E331_gs", "gs"),
]


def _mid_window_step(session, run):
    import run_stageE_fit as F
    runs = F.e300_runs("_streak0.6", "step_selection_bmadsign.json") if session == "E300" else F.e331_runs()
    r = next(q for q in runs if q["run"] == run)     # E300: the corrected-sign windows every Stage E-G fit used
    w = sorted(r["window"])
    return w[len(w) // 2]


def _set_root(fit_json):
    """MFFF bundles live in the stageG_mfff worktree; the XTCAVF ones resolve either way."""
    import os
    os.environ["XTCAV_TWOBUNCH_ROOT"] = str(MFFF_ROOT)


def render():
    import torch
    sys.path.insert(0, str(REPO / "scripts"))
    _set_root(None)
    import run_stageE_fit as F
    from stageF_make_bmad_probe import reset
    from stageF_score_bmad_probe import bmad_beam, build, render as bmad_render
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {f"{s}/{r}": _mid_window_step(s, r) for s, r in FRAMES}
    print("frames:", steps, flush=True)
    cache, tvs = {}, {}
    with torch.no_grad():
        for g, (lab, stem, state, nominal) in enumerate(GALLERY):
            d = json.loads((FITS / f"{stem}.json").read_text())
            try:
                F.configure_from_fit(d)
                best = min(d["fits"], key=lambda q: q["final_img_loss"])
                _, _, models, tgts, metas, _ = F.make_models(d["sessions"], d["variant"], "full", dev, seed=best["seed"])
                F.load_state(models, best["state"])
            except Exception as e:          # older fit JSONs may not rebuild; the figure then leaves the row out
                print(f"{stem}: cannot rebuild ({type(e).__name__}: {e})", flush=True)
                continue
            for (sess, run) in FRAMES:
                k = d["sessions"].index(sess)
                m, t, meta = models[k], tgts[k], metas[k]
                if state == "reset":
                    reset(m)
                if nominal and getattr(m, "veff_frac", None) is not None:
                    m.veff_frac.zero_()
                j = next(i for i, q in enumerate(meta) if q["run"] == run and q["step"] == steps[f"{sess}/{run}"])
                s = 0 if (sess == "E300" or float(t["images"][0, j].sum()) > 0) else 1
                im = m.forward_full(rows=[j])[0][s, 0].cpu().numpy()
                real = t["images"][s, j].cpu().numpy()
                cache[f"g{g}_{sess}_{run}"] = im
                cache[f"real_{sess}_{run}"] = real
                tvs[f"g{g}_{sess}_{run}"] = float(np.abs(im - real).sum())
                print(f"{stem} {state} {sess}/{run} step {steps[f'{sess}/{run}']} slot {s}: TV {tvs[f'g{g}_{sess}_{run}']:.3f}",
                      flush=True)
            del models
            torch.cuda.empty_cache()
        for b, (lab, probe, point) in enumerate(BMAD):
            pdir = DATA / probe
            pr = json.loads((pdir / "probe.json").read_text())
            pt = pr["points"][point]
            m, t, pos, _ = build(str(REPO / pt["fit"]), pt["state"], dev)
            for (sess, run) in FRAMES:
                if sess != "E331":
                    continue
                st = steps[f"{sess}/{run}"]
                q = next(q for q in pr["rows"] if q["point"] == point and q["run"] == run and q["step"] == st)
                j = pos[(run, st)]
                s = 0 if float(t["images"][0, j].sum()) > 0 else 1
                real = t["images"][s, j].cpu().numpy()
                ci = m.forward_full(rows=[j], sep_cal_scaled=F.E331_CAL_SCALED)[0][s, 0].cpu().numpy()
                beam, qd, qw, _ = bmad_beam(m, pdir / f"sample_{q['idx']:05d}_XTCAVF.h5")
                bi = bmad_render(m, beam, qd, qw, j)[0][s, 0].cpu().numpy()
                cache[f"b{b}_cnf_{run}"], cache[f"b{b}_bmad_{run}"], cache[f"b{b}_real_{run}"] = ci, bi, real
                tvs[f"b{b}_cnf_{run}"] = float(np.abs(ci - real).sum())
                tvs[f"b{b}_bmad_{run}"] = float(np.abs(bi - real).sum())
                print(f"{probe} {point} {run} step {st}: surrogate {tvs[f'b{b}_cnf_{run}']:.3f}, "
                      f"Bmad {tvs[f'b{b}_bmad_{run}']:.3f}", flush=True)
            del m
            torch.cuda.empty_cache()
    np.savez_compressed(OUT / "renders.npz", **cache)
    (OUT / "renders_meta.json").write_text(json.dumps({"steps": steps, "tv": tvs}, indent=1))
    print(f"-> {OUT / 'renders.npz'}")


# ----------------------------------------------------------------------------- figures (CPU)
INK, MUTED, FAINT, GRID = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1"
BLUE, ORANGE = "#2a78d6", "#eb6834"            # E331 / surrogate = blue, E300 = orange; Bmad = INK
MODELS = [  # (plain name, stage, E331-only fits {free, bounded}, joint fits {free, bounded})
    ("Widebox model", "E–F", {"before": "E331_v2", "free": "E331_F3b", "bounded": "E331_F3b_vb10"},
     {"before": "E300+E331_B_v2", "free": "E300+E331_B_F3b", "bounded": "E300+E331_B_F3b_vb10"}),
    ("Warm-started control", "F", {"free": "E331_F3b_fc", "bounded": "E331_F3b_fc_vb10"},
     {"free": "E300+E331_B_F3b_fc", "bounded": "E300+E331_B_F3b_fc_vb10"}),
    ("Old-frame from-scratch model", "F", {"free": "E331_F3b_f", "bounded": "E331_F3b_f_vb10"},
     {"free": "E300+E331_B_F3b_f", "bounded": "E300+E331_B_F3b_f_vb10"}),
    ("Early MFFF model", "G", {"bounded": "E331_G_early_fz5_vb10"}, {}),
    ("BC20 fine-tuned MFFF model", "G", {"bounded": "E331_G_bc20_vb10"}, {"bounded": "E300+E331_B_G_bc20_vb10"}),
    ("From-scratch MFFF model", "G", {"bounded": "E331_G_scratch_vb10"}, {"bounded": "E300+E331_B_G_scratch_vb10"}),
]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": FAINT, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.titlelocation": "left", "savefig.facecolor": "white"})
    return plt


def _summary(stem):
    """stageF_fit_summary's per-session medians over streaked runs of the fitted-window TV (and E331 held-out), read
    directly so that the Stage E fits (no separation ratios in their score_full) work too."""
    d = json.loads((FITS / f"{stem}.json").read_text())
    s = d["score_full"]["summary"]
    out = {"img": min(f["final_img_loss"] for f in d["fits"])}
    for sess in d["sessions"]:
        runs = [v for k, v in s.items() if k.startswith(sess + "/") and str(v.get("image", "")).startswith("streaked")]
        out[f"{sess} fit TV"] = float(np.median([v["fit"]["tv"] for v in runs]))
        if sess == "E331":
            out["E331 held-out"] = float(np.median([v["heldout"]["tv"] for v in runs if v.get("heldout")]))
    return out


def _clean(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def fig_scoreboard(plt):
    """Median per-run image error over the fitted windows, every model, E331 alone and joint."""
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    ylab = [f"{n}  (Stage {s})" for n, s, _, _ in MODELS]
    y = np.arange(len(MODELS))[::-1]
    rows = {}
    for (n, s, e331, joint), yy in zip(MODELS, y):
        for key, stem in list(e331.items()) + [("j_" + k, v) for k, v in joint.items()]:
            rows[(n, key)] = _summary(stem)
    ax = axs[0]
    for (n, s, e331, joint), yy in zip(MODELS, y):
        for key, mk in (("before", "x"), ("free", "o"), ("bounded", "o")):
            if key in e331:
                v = rows[(n, key)]["E331 fit TV"]
                ax.plot(v, yy, mk, ms=7 if mk == "o" else 6, mfc=("white" if key == "free" else BLUE) if mk == "o" else BLUE,
                        mec=BLUE, mew=1.4, zorder=3)
                left = key == "free"
                ax.text(v + (-0.012 if left else 0.012), yy, f"{v:.2f}", ha="right" if left else "left", va="center",
                        fontsize=7.2, color=MUTED)
        if "free" in e331 and "bounded" in e331:
            ax.plot([rows[(n, "free")]["E331 fit TV"], rows[(n, "bounded")]["E331 fit TV"]], [yy, yy], color=FAINT, lw=1.2,
                    zorder=1)
    ax.set_title("E331 fitted on its own")
    ax.set_xlabel("surrogate's image error (TV), median over the 12 streaked runs")
    ax.set_yticks(y, ylab)
    ax.set_xlim(0.6, 1.1)
    _clean(ax)
    ax = axs[1]
    for (n, s, e331, joint), yy in zip(MODELS, y):
        for key, mk in (("before", "x"), ("free", "o"), ("bounded", "o")):
            if key not in joint:
                continue
            r = rows[(n, "j_" + key)]
            for sess, c, dy in (("E331", BLUE, 0.12), ("E300", ORANGE, -0.12)):
                v = r[f"{sess} fit TV"]
                ax.plot(v, yy + dy, mk if mk == "x" else ("s" if sess == "E300" else "o"), ms=6.5 if mk != "x" else 6,
                        mfc=("white" if key == "free" else c) if mk != "x" else c, mec=c, mew=1.4, zorder=3)
    ax.set_title("E300 + E331 fitted together")
    ax.set_xlabel("surrogate's image error (TV), median over each session's runs")
    ax.set_xlim(0.6, 1.1)
    _clean(ax)
    from matplotlib.lines import Line2D
    axs[1].annotate("E300: Stage E, free and bounded\nall at 0.71 (markers coincide)", xy=(0.712, y[0] - 0.12),
                    xytext=(0.80, y[0] - 0.55), fontsize=7, color=MUTED, arrowprops=dict(arrowstyle="-", color=FAINT, lw=0.8))
    h = [Line2D([], [], ls="", marker="o", ms=7, mfc=BLUE, mec=BLUE, label="E331"),
         Line2D([], [], ls="", marker="s", ms=6.5, mfc=ORANGE, mec=ORANGE, label="E300"),
         Line2D([], [], ls="", marker="o", ms=7, mfc=MUTED, mec=MUTED, label="filled: E331 streak bounded ±10 %"),
         Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=MUTED, mew=1.4, label="open: E331 streak free"),
         Line2D([], [], ls="", marker="x", ms=6, mec=MUTED, mew=1.4, label="×: Stage E, before the L2 anchor fix")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.56, 0.02),
               columnspacing=1.2, handletextpad=0.3)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.92, bottom=0.3)
    fig.savefig(OUT / "scoreboard.png", dpi=170)
    plt.close(fig)
    return rows


def _probe_summary(probe):
    return json.loads((DATA / probe / "score.json").read_text())["summary"]


def fig_bmad_check(plt):
    """Image error vs measured, reset -> fitted, surrogate and Bmad; and surrogate vs Bmad at the same settings."""
    checks = [("Warm-started control,\nstreak free (Stage F)", "s2e_probe_E331_fc", "fc"),
              ("Warm-started control, per-run\nL2 freedom frozen (Stage F)", "s2e_probe_E331_frz", "frz"),
              ("BC20 fine-tuned MFFF model,\nstreak bounded (Stage G)", "s2e_probe_E331_gb", "gb"),
              ("From-scratch MFFF model,\nstreak bounded (Stage G)", "s2e_probe_E331_gs", "gs")]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.5), sharey=True, gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.06})
    y = np.arange(len(checks))[::-1]
    for (lab, probe, pt), yy in zip(checks, y):
        s = _probe_summary(probe)
        fit, res = s[pt]["all"], s.get(pt + "_reset", {}).get("all")
        for key, c, dy in (("tv_cnf_fit", BLUE, 0.13), ("tv_bmad_fit", INK, -0.13)):
            if res is not None:
                axs[0].annotate("", xy=(fit[key], yy + dy), xytext=(res[key], yy + dy),
                                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=3, shrinkB=3, mutation_scale=9))
                axs[0].plot(res[key], yy + dy, "o", ms=6.5, mfc="white", mec=c, mew=1.4, zorder=3)
            axs[0].plot(fit[key], yy + dy, "o", ms=6.5, mfc=c, mec=c, zorder=3)
            axs[0].text(fit[key] - 0.025, yy + dy, f"{fit[key]:.2f}", ha="right", va="center", fontsize=7.2, color=MUTED)
            if res is not None:
                axs[0].text(res[key] + 0.025, yy + dy, f"{res[key]:.2f}", ha="left", va="center", fontsize=7.2,
                            color=MUTED)
        for st, mf in (("reset", "white"), ("fit", INK)):
            d = res if st == "reset" else fit
            if d is not None:
                axs[1].plot(d["tv_cnf_bmad_fit"], yy, "o", ms=6.5, mfc=mf, mec=INK, mew=1.4, zorder=3)
                axs[1].text(d["tv_cnf_bmad_fit"], yy + 0.2, f"{d['tv_cnf_bmad_fit']:.2f}", ha="center", va="bottom",
                            fontsize=7, color=MUTED)
    axs[0].set_yticks(y, [c[0] for c in checks])
    axs[0].set_title("Image error against the measured E331 images")
    axs[0].set_xlabel("TV, median over all 237 fitted steps (fit's own streak)")
    axs[0].set_xlim(0.55, 1.8)
    axs[1].set_title("Surrogate vs Bmad, same settings")
    axs[1].set_xlabel("TV between the two images")
    axs[1].set_xlim(0.3, 1.5)
    for a in axs:
        _clean(a)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=6.5, mfc=BLUE, mec=BLUE, label="surrogate"),
         Line2D([], [], ls="", marker="o", ms=6.5, mfc=INK, mec=INK, label="Bmad (start-to-end simulation)"),
         Line2D([], [], ls="", marker="o", ms=6.5, mfc="white", mec=INK, mew=1.4, label="open: prior state"),
         Line2D([], [], ls="", marker="o", ms=6.5, mfc=INK, mec=INK, label="filled: fitted state")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.58, -0.02))
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.25)
    fig.savefig(OUT / "bmad_check.png", dpi=170)
    plt.close(fig)


def _img(ax, im, vmax, txt=None):
    ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if txt:
        ax.text(0.97, 0.06, txt, color="white", fontsize=7.6, ha="right", va="bottom", transform=ax.transAxes,
                fontweight="bold")


def _crop(ims, frac=0.995):
    """Common crop box (rows, cols) around the measured image's support, padded 15 %."""
    re_ = ims[0]
    ys, xs = np.nonzero(re_ > np.percentile(re_, 99.0) * 0.02)
    tot = [a for a in ims]
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    for im in tot[1:]:
        yy, xx = np.nonzero(im > im.max() * 0.03)
        if len(yy):
            y0, y1, x0, x1 = min(y0, yy.min()), max(y1, yy.max()), min(x0, xx.min()), max(x1, xx.max())
    py, px = int(0.12 * (y1 - y0)) + 3, int(0.12 * (x1 - x0)) + 3
    H, W = re_.shape
    return slice(max(0, y0 - py), min(H, y1 + py + 1)), slice(max(0, x0 - px), min(W, x1 + px + 1))


def fig_gallery(plt, cache, meta):
    rows = [("Measured", None)] + [(lab, g) for g, (lab, *_) in enumerate(GALLERY)]
    rows = [rows[0], rows[6], rows[1], rows[2], rows[3], rows[4], rows[5]]   # measured, no fit, then by stage
    cols = [f"{s}_{r}" for s, r in FRAMES]
    sign = {"E331_16022": "−90°", "E331_16029": "+90°", "E300_15673": "−90°"}
    ttl = {"E331_16022": "E331 run 16022: fits well", "E331_16029": "E331 run 16029: fits poorly",
           "E300_15673": "E300 run 15673"}
    fig = plt.figure(figsize=(9.6, 11.0))
    gs = fig.add_gridspec(len(rows), len(cols), left=0.2, right=0.99, top=0.95, bottom=0.01, hspace=0.07, wspace=0.05)
    for c, key in enumerate(cols):
        real = cache[f"real_{key}"]
        sl = _crop([real] + [cache[f"g{g}_{key}"] for _, g in rows[1:] if f"g{g}_{key}" in cache])
        vmax = float(np.percentile(real, 99.7))
        st = meta["steps"][key.replace("_", "/")]
        for r, (lab, g) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            if g is None:
                _img(ax, real[sl], vmax)
                ax.set_title(f"{ttl[key]}\nstep {st}, TCAV {sign[key]}", fontsize=8.6, loc="center", color=INK,
                             fontweight="bold")
            elif f"g{g}_{key}" in cache:
                _img(ax, cache[f"g{g}_{key}"][sl], vmax, f"TV {meta['tv'][f'g{g}_{key}']:.2f}")
            else:
                ax.axis("off")
            if c == 0:
                ax.text(-0.05, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=8.2, color=INK,
                        fontweight="bold" if g is None else "normal", linespacing=1.25)
    fig.savefig(OUT / "gallery.png", dpi=160)
    plt.close(fig)


def fig_bmad_images(plt, cache, meta):
    runs = ["16022", "16029"]
    rows = [("Measured", None, None)]
    for b, (lab, _, _) in enumerate(BMAD):
        rows += [(f"{lab}:\nsurrogate", b, "cnf"), ("Bmad at the\nsame settings", b, "bmad")]
    fig = plt.figure(figsize=(7.6, 10.4))
    gs = fig.add_gridspec(len(rows), len(runs), left=0.3, right=0.99, top=0.95, bottom=0.01, hspace=0.07, wspace=0.05)
    sign = {"16022": "−90°", "16029": "+90°"}
    for c, run in enumerate(runs):
        real = cache[f"b0_real_{run}"]
        sl = _crop([real] + [cache[f"b{b}_{k}_{run}"] for _, b, k in rows[1:]])
        vmax = float(np.percentile(real, 99.7))
        for r, (lab, b, k) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            if b is None:
                _img(ax, real[sl], vmax)
                ax.set_title(f"E331 run {run}\nstep {meta['steps']['E331/' + run]}, TCAV {sign[run]}", fontsize=8.6,
                             loc="center", color=INK, fontweight="bold")
            else:
                _img(ax, cache[f"b{b}_{k}_{run}"][sl], vmax, f"TV {meta['tv'][f'b{b}_{k}_{run}']:.2f}")
            if c == 0:
                ax.text(-0.05, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=8.0,
                        color=INK if k != "bmad" else MUTED, fontweight="bold" if b is None else "normal", linespacing=1.25)
    fig.savefig(OUT / "bmad_images.png", dpi=160)
    plt.close(fig)


def fig_witness(plt):
    """Surrogate / Bmad bunch length (rms) on the Bmad probe beams, by model."""
    models = [("Warm-started\ncontrol (F)", "cnf_f_ctrl"), ("Early\nMFFF (G)", "cnf_g_early"),
              ("BC20 fine-\ntuned MFFF (G)", "cnf_g_bc20"), ("Old-frame from\nscratch (F)", "cnf_f"),
              ("From-scratch\nMFFF (G)", "cnf_g_scratch")]
    sets = [("s2e_probe_E331_fc", ("fc", "fc_reset")), ("s2e_probe_E331_frz", ("frz",)),
            ("s2e_probe_E331_gb", ("gb", "gb_reset")), ("s2e_probe_E331_gs", ("gs", "gs_reset"))]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, bunch, ttl in ((axs[0], "witness", "Witness bunch length"), (axs[1], "drive", "Drive bunch length")):
        for i, (lab, m) in enumerate(models):
            vals, common = [], []
            for probe, pts in sets:
                if m == "cnf_f" and probe in ("s2e_probe_E331_gb", "s2e_probe_E331_gs"):
                    continue          # an XTCAVF model given MFFF-frame states: not meaningful
                f = DATA / probe / f"moments_{m}.json"
                if not f.exists():
                    continue
                s = json.loads(f.read_text())["summary"]
                for p in pts:
                    if p in s:
                        vals.append((s[p][f"{bunch}_rms_cnf_over_bmad"], probe in ("s2e_probe_E331_fc", "s2e_probe_E331_frz")))
            x = i + np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.array([i])
            for xx, (v, c) in zip(x, vals):
                ax.plot(xx, v, "o" if c else "s", ms=5 if c else 4.6, mfc="white", mec=BLUE if c else MUTED, mew=1.2, zorder=3)
            common = [v for v, c in vals if c]
            if common:
                med = float(np.median(common))
                ax.plot([i - 0.25, i + 0.25], [med, med], color=BLUE, lw=2.4, solid_capstyle="round", zorder=4)
                ax.text(i + 0.3, med, f"{med:.2f}", va="center", fontsize=7.4, color=MUTED)
        ax.axhline(1.0, color=INK, lw=0.9, ls="--", zorder=1)
        ax.axvline(2.5, color=FAINT, lw=0.8)
        ax.set_xticks(range(len(models)), [lab for lab, _ in models], fontsize=7.4)
        ax.set_xlim(-0.5, len(models) - 0.3)
        ax.set_title(ttl)
        ax.set_ylim(0.5, 1.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.text(1.0, 1.17, "fine-tuned from the old model", ha="center", fontsize=7.2, color=MUTED)
        ax.text(3.5, 1.17, "trained from scratch", ha="center", fontsize=7.2, color=MUTED)
    axs[0].set_ylabel("surrogate / Bmad (rms length)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=BLUE, mew=1.2, label="old-frame probe states (all models)"),
         Line2D([], [], ls="", marker="s", ms=4.6, mfc="white", mec=MUTED, mew=1.2, label="MFFF-frame probe states"),
         Line2D([], [2], color=BLUE, lw=2.4, label="median over the three old-frame states")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.27)
    fig.savefig(OUT / "witness_length.png", dpi=170)
    plt.close(fig)


def figures():
    plt = _style()
    cache = dict(np.load(OUT / "renders.npz"))
    meta = json.loads((OUT / "renders_meta.json").read_text())
    rows = fig_scoreboard(plt)
    (OUT / "scoreboard.json").write_text(json.dumps({f"{k[0]} | {k[1]}": v for k, v in rows.items()}, indent=1,
                                                    default=float))
    fig_bmad_check(plt)
    fig_gallery(plt, cache, meta)
    fig_bmad_images(plt, cache, meta)
    fig_witness(plt)
    print(f"-> {OUT}/*.png")


if __name__ == "__main__":
    {"render": render, "figures": figures}[sys.argv[1]]()
