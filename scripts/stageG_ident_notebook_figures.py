"""Notebook figures for the Stage G identifiability write-up (lab-notebook/claude/drafts/2026-11-09_gpsr-stageG-identifiability.md).

  render   GPU: measured / surrogate / Bmad images at two E331 steps for the full fit and the identified-directions fit,
           cached in results/stageG/notebook/ident_renders.npz (a few GB beside a running fit)
  figures  every PNG from the cache and the result JSONs (CPU); rows whose result is missing are left out

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_ident_notebook_figures.py render
  PYTHONPATH=$PWD/src python scripts/stageG_ident_notebook_figures.py figures
-> results/stageG/notebook/ident_*.png
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "notebook"
FITS = REPO / "results" / "stageE" / "fits"
DATA = REPO / "data"
IDENT = REPO / "results" / "stageG" / "identifiability"
sys.path.insert(0, str(REPO / "scripts"))

INK, MUTED, FAINT, GRID = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1"
BLUE = "#2a78d6"                     # surrogate = blue, Bmad = INK (as in the Stage E-G write-up)

PLAIN = {
    "L1EnergyOffset": "L1 energy", "L2EnergyOffset": "L2 energy", "L3EnergyOffset": "L3 energy",
    "S1ELkG": "S1EL strength", "S2ELkG": "S2EL strength", "S3ELkG": "S3EL strength",
    "S1ER_dkG": "S1ER − S1EL strength", "S2ER_dkG": "S2ER − S2EL strength", "S3ER_dkG": "S3ER − S3EL strength",
    "S1EL_xOffset": "S1EL mover x", "S1EL_yOffset": "S1EL mover y", "S2EL_xOffset": "S2EL mover x",
    "S2EL_yOffset": "S2EL mover y", "S2ER_xOffset": "S2ER mover x", "S2ER_yOffset": "S2ER mover y",
    "S1ER_xOffset": "S1ER mover x", "S1ER_yOffset": "S1ER mover y",
    "L0BPhaseSet": "L0B phase", "L0BEnergyOffset": "L0B energy",
    "laser_timing_ps": "laser timing", "GUNF:rf_field_scale": "gun field", "GUNF:theta0_deg": "gun phase",
    "distgen:t_dist:dists:d2:avg_t:value": "drive laser delay", "drive_fraction": "drive charge fraction",
    "distgen:total_charge:value": "bunch charge", "L0AF_phase_offset_deg": "L0A phase",
    "SOL10111:solenoid_field_scale": "gun solenoid", "distgen:r_dist:sigma_xy:value": "laser spot size",
    "distgen:r_dist:truncation_radius:value": "laser truncation radius", "distgen:start:MTE:value": "cathode MTE",
    "distgen:t_dist:dists:d1:sigma_t:value": "witness pulse length",
    "distgen:t_dist:dists:d2:sigma_t:value": "drive pulse length",
    "Q19851kG": "BC20 launch quad 851", "Q19871kG": "BC20 launch quad 871",
    "ff:Q5FFkG": "FF quad Q5FF", "ff:Q4FFkG": "FF quad Q4FF", "ff:Q3FFkG": "FF quad Q3FF",
    "ff:XC1FFkG": "FF corrector XC1FF", "ff:YC1FFkG": "FF corrector YC1FF", "ff:YC2FFkG": "FF corrector YC2FF",
    "ff:XC3FFkG": "FF corrector XC3FF",
}
GROUPS = ["Injector", "BC20 sextupole strengths", "BC20 sextupole movers", "Linacs and BC20 quads", "Final focus"]

# real-data Bmad checks: (label, probe, point); prior state = the from-scratch fit's reset point
REAL = [
    ("Prior state (no fit)", "s2e_probe_E331_gs", "gs_reset"),
    ("Full fit, 41 inputs", "s2e_probe_E331_gs", "gs"),
    ("Injector frozen, 28", "s2e_probe_E331_noinj", "noinj"),
    ("Injector + sextupole\nstrengths frozen, 22", "s2e_probe_E331_noinjsext", "noinjsext"),
    ("Identified directions,\n10 % cut: 10", "s2e_probe_E331_sub10", "sub10"),
    ("Identified directions,\n5 % cut: 16", "s2e_probe_E331_sub05", "sub05"),
    ("Identified directions,\n2 % cut: 27", "s2e_probe_E331_sub02", "sub02"),
    ("Joint E300 + E331,\n20 shared directions", "s2e_probe_E331_jointA", "jointA"),
]
# recovery tests: truth -> rows (label, fit tag or None for the prior state, probe, point)
RECOVERY = {
    "A": ("Known answer A (the BC20 model's fitted state)", [
        ("Prior state", "E331_R_gb_full", None, None),
        ("Full fit", "E331_R_gb_full", "s2e_probe_E331_R_gb_full", "R_gb_full"),
        ("Injector frozen", "E331_R_gb_noinj", "s2e_probe_E331_R_gb_noinj", "R_gb_noinj"),
        ("Injector + sextupoles frozen", "E331_R_gb_noinjsext", "s2e_probe_E331_R_gb_noinjsext", "R_gb_noinjsext"),
        ("Identified directions (5 %)", "E331_R_gb_sub05", "s2e_probe_E331_R_gb_sub05", "R_gb_sub05")]),
    "B": ("Known answer B (random 1σ state)", [
        ("Prior state", "E331_R_tB_full", None, None),
        ("Full fit", "E331_R_tB_full", "s2e_probe_E331_R_tB_full", "R_tB_full"),
        ("Injector frozen", "E331_R_tB_noinj", "s2e_probe_E331_R_tB_noinj", "R_tB_noinj"),
        ("Injector + sextupoles frozen", "E331_R_tB_noinjsext", "s2e_probe_E331_R_tB_noinjsext", "R_tB_noinjsext"),
        ("Identified directions (5 %)", "E331_R_tB_sub05", "s2e_probe_E331_R_tB_sub05", "R_tB_sub05")]),
}
TRUTH_PROBE = {"A": ("s2e_probe_E331_gb", "gb"), "B": ("s2e_probe_E331_tB", "tB")}
FRAME_RUNS = ["16022", "16029"]
IMG_FITS = [("Full fit", "s2e_probe_E331_gs", "gs"), ("Identified directions (5 %)", "s2e_probe_E331_sub05", "sub05")]


def group(k):
    from stageG_recovery_score import group as g
    return {"injector": "Injector", "sextupoles": "BC20 sextupole strengths", "movers": "BC20 sextupole movers",
            "final focus": "Final focus", "linac and other": "Linacs and BC20 quads"}[g(k)]


def _score(probe, point):
    p = DATA / probe / "score.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["summary"].get(point, {}).get("all")


def _cross(fit, state, point):
    p = IDENT / f"crossscore_{fit}_{state}_{point}.json"
    return json.loads(p.read_text())["summary"]["all"] if p.exists() else None


# ----------------------------------------------------------------------------- render (GPU)
def render():
    import os
    import torch
    os.environ["XTCAV_TWOBUNCH_ROOT"] = "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff"
    import run_stageE_fit as F
    from stageF_score_bmad_probe import bmad_beam, build, render as bmad_render
    from stageEFG_notebook_figures import _mid_window_step
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {r: _mid_window_step("E331", r) for r in FRAME_RUNS}
    cache, tvs = {}, {}
    with torch.no_grad():
        for b, (lab, probe, point) in enumerate(IMG_FITS):
            pdir = DATA / probe
            pr = json.loads((pdir / "probe.json").read_text())
            pt = pr["points"][point]
            m, t, pos, _ = build(str(REPO / pt["fit"]), pt["state"], "cuda")
            for run in FRAME_RUNS:
                st = steps[run]
                q = next(q for q in pr["rows"] if q["point"] == point and q["run"] == run and q["step"] == st)
                j = pos[(run, st)]
                s = 0 if float(t["images"][0, j].sum()) > 0 else 1
                real = t["images"][s, j].cpu().numpy()
                ci = m.forward_full(rows=[j], sep_cal_scaled=F.E331_CAL_SCALED)[0][s, 0].cpu().numpy()
                beam, qd, qw, _ = bmad_beam(m, pdir / f"sample_{q['idx']:05d}_XTCAVF.h5")
                bi = bmad_render(m, beam, qd, qw, j)[0][s, 0].cpu().numpy()
                cache[f"b{b}_cnf_{run}"], cache[f"b{b}_bmad_{run}"], cache[f"real_{run}"] = ci, bi, real
                tvs[f"b{b}_cnf_{run}"] = float(np.abs(ci - real).sum())
                tvs[f"b{b}_bmad_{run}"] = float(np.abs(bi - real).sum())
                print(f"{probe} {point} {run} step {st}: surrogate {tvs[f'b{b}_cnf_{run}']:.3f}, "
                      f"Bmad {tvs[f'b{b}_bmad_{run}']:.3f}", flush=True)
            del m
            torch.cuda.empty_cache()
    np.savez_compressed(OUT / "ident_renders.npz", **cache)
    (OUT / "ident_renders_meta.json").write_text(json.dumps({"steps": steps, "tv": tvs}, indent=1))
    print(f"-> {OUT / 'ident_renders.npz'}")


# ----------------------------------------------------------------------------- figures (CPU)
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": FAINT, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.titlelocation": "left", "savefig.facecolor": "white"})
    return plt


def _clean(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def fig_sensitivity(plt):
    """Left: how strongly the E331 images respond to each direction in input space (relative singular values),
    E331 alone and E300 + E331 together, with the three cuts. Right: how free each input is in the restricted fit at
    each cut, diag(V V^T) over the kept directions (pull units): 0 = frozen, 1 = can move on its own; the values sum
    to the number of directions, so an input with 0.5 moves only together with others."""
    e = json.loads((IDENT / "E331_scratch_prior.json").read_text())
    j = json.loads((IDENT / "joint_scratch_prior.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 6.4), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.55})
    ax = axs[0]
    ke, kj = ([d["marginal"][f"cut{c:g}"]["k"] for c in (0.1, 0.05, 0.02)] for d in (e, j))
    for rel, lab, c, mk in ((e["marginal"]["relative"], "E331 images alone: {} / {} / {} directions".format(*ke), INK, "o"),
                            (j["marginal"]["relative"], "E300 + E331, one shared state: {} / {} / {}".format(*kj), BLUE,
                             "s")):
        n = np.arange(1, len(rel) + 1)
        ax.semilogy(n, rel, mk, ms=4.2, color=c, mfc=c if mk == "o" else "white", mew=1.1, label=lab, zorder=3)
    for cut in (0.1, 0.05, 0.02):
        ax.axhline(cut, color=FAINT, lw=1, ls="--", zorder=1)
        ax.text(53.5, cut, f"{cut:.0%} cut", va="bottom", ha="right", fontsize=7.4, color=MUTED)
    ax.set_xlim(0, 54)
    ax.set_ylim(3e-4, 1.6)
    ax.set_xlabel("direction in input space, strongest first")
    ax.set_ylabel("image response relative to the strongest direction")
    ax.set_title("How many directions the images see")
    ax.legend(loc="lower left", frameon=False, fontsize=7.4, title="directions kept at the 10 / 5 / 2 % cuts",
              title_fontsize=7.4, alignment="left")
    _clean(ax, xgrid=False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax = axs[1]
    free = {}
    for cut in (0.1, 0.05, 0.02):     # freedom in the restricted fit: diag(V V^T), V = the kept directions (pull units)
        sd = json.loads((IDENT / f"subspace_E331_scratch_prior_cut{cut:g}.json").read_text())
        V = np.array(sd["directions"])
        free[cut] = dict(zip(sd["names"], (V ** 2).sum(1)))
    rows = []
    for g in GROUPS:
        ks = sorted([k for k in free[0.05] if group(k) == g], key=lambda k: -free[0.05][k])
        rows.append((g, None))
        rows += [(PLAIN.get(k, k), k) for k in ks]
    y = np.arange(len(rows))[::-1]
    sty = {0.1: ("10 % cut (10 directions)", "#A9AFB8", "v"), 0.05: ("5 % cut (16)", MUTED, "o"),
           0.02: ("2 % cut (27)", INK, "s")}
    for (lab, k), yy in zip(rows, y):
        if k is None:
            ax.text(-0.02, yy, lab, ha="right", va="center", fontsize=7.8, fontweight="bold", color=INK,
                    transform=ax.get_yaxis_transform())
            continue
        v = [free[c][k] for c in (0.1, 0.05, 0.02)]
        ax.plot([min(v), max(v)], [yy, yy], color=GRID, lw=2.0, zorder=2)
    for c, (lab, col, mk) in sty.items():
        yy = [y0 for (l, k), y0 in zip(rows, y) if k is not None]
        ax.plot([free[c][k] for l, k in rows if k is not None], yy, mk, ms=4.6, color=col, label=lab, zorder=3, ls="")
    ax.set_yticks([yy for (lab, k), yy in zip(rows, y) if k is not None],
                  [lab for lab, k in rows if k is not None], fontsize=7.2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("freedom in the restricted fit (0 = frozen, 1 = free on its own)")
    ax.set_title("How free each input is at each cut")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.075), ncol=3, frameon=False, fontsize=7.2)
    _clean(ax)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.12)
    fig.savefig(OUT / "ident_sensitivity.png", dpi=170)
    plt.close(fig)


def _dumbbell(ax, rows, ref=None):
    """rows: (label, surrogate TV, Bmad TV); surrogate (blue) and Bmad (ink) joined by a line = the surrogate's
    overclaim. ref: (value, label) vertical reference."""
    y = np.arange(len(rows))[::-1]
    for (lab, c, b), yy in zip(rows, y):
        ax.plot([c, b], [yy, yy], color=FAINT, lw=2.2, zorder=2, solid_capstyle="round")
        ax.plot(c, yy, "o", ms=7, color=BLUE, zorder=3)
        ax.plot(b, yy, "o", ms=7, color=INK, zorder=3)
        lo, hi = (c, b) if c <= b else (b, c)
        ax.text(lo - 0.03, yy, f"{lo:.2f}", ha="right", va="center", fontsize=7.2, color=MUTED)
        ax.text(hi + 0.03, yy, f"{hi:.2f}", ha="left", va="center", fontsize=7.2, color=MUTED)
    if ref is not None:
        ax.axvline(ref[0], color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(ref[0], y[0] + 0.62, ref[1], ha="center", va="bottom", fontsize=7.2, color=MUTED)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    _clean(ax)


def _legend(fig, y=-0.01):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=7, color=BLUE, label="surrogate (what the fit sees)"),
         Line2D([], [], ls="", marker="o", ms=7, color=INK, label="Bmad at the same settings (what the machine state gives)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.55, y))


def fig_real(plt):
    rows, xs = [], []
    for lab, probe, pt in REAL:
        s = _score(probe, pt)
        if s is None:
            print(f"real: {probe} {pt} not scored yet, left out")
            continue
        rows.append((lab, s["tv_cnf_fit"], s["tv_bmad_fit"]))
        xs.append(s["tv_cnf_bmad_fit"])
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 0.55 * len(rows) + 1.6), sharey=True,
                            gridspec_kw={"width_ratios": [1.8, 1], "wspace": 0.06})
    _dumbbell(axs[0], rows, ref=(rows[0][2], "prior state in Bmad"))
    axs[0].set_xlim(0.6, 1.75)
    axs[0].set_xlabel("image error against the measured E331 images (TV, median over 237 steps)")
    axs[0].set_title("Real data: claimed vs real image match")
    y = np.arange(len(rows))[::-1]
    for x, yy in zip(xs, y):
        axs[1].plot(x, yy, "o", ms=7, mfc="white", mec=INK, mew=1.4, zorder=3)
        axs[1].text(x + 0.03, yy, f"{x:.2f}", ha="left", va="center", fontsize=7.2, color=MUTED)
    axs[1].set_xlim(0.3, 1.6)
    axs[1].set_xlabel("TV between surrogate and Bmad images")
    axs[1].set_title("Surrogate vs Bmad, same settings")
    _clean(axs[1])
    _legend(fig)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.9, bottom=0.2 if len(rows) < 6 else 0.14)
    fig.savefig(OUT / "ident_real.png", dpi=170)
    plt.close(fig)


def fig_recovery(plt):
    """Per known answer: image error against the known-answer images (surrogate, Bmad) and input error vs the truth."""
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 6.2), gridspec_kw={"width_ratios": [1.8, 1], "wspace": 0.1,
                                                                     "hspace": 0.55})
    for r, key in enumerate(("A", "B")):
        title, spec = RECOVERY[key]
        rows, errs = [], []
        for lab, fit, probe, pt in spec:
            if probe is None:
                s = _cross(fit, "reset", "gs_reset")
            else:
                s = _score(probe, pt)
            rec = FITS / f"{fit}.recovery.json"
            if s is None or not rec.exists():
                print(f"recovery {key}: {lab} not ready, left out")
                continue
            rv = json.loads(rec.read_text())
            rows.append((lab, s["tv_cnf_fit"], s["tv_bmad_fit"]))
            errs.append(rv["pull_truth_rms"] if probe is None else rv["pull_error_rms"])
        floor = _cross(spec[1][1], "fitted", TRUTH_PROBE[key][1])
        _dumbbell(axs[r, 0], rows)
        if floor is not None:
            axs[r, 0].axvline(floor["tv_bmad_fit"], color=MUTED, lw=1, ls=":", zorder=1)
            axs[r, 0].text(floor["tv_bmad_fit"] + 0.02, len(rows) - 0.45, "true inputs in Bmad", fontsize=7.2,
                           color=MUTED, va="bottom")
        axs[r, 0].set_xlim(0, 1.75)
        axs[r, 0].set_xticks(np.arange(0, 1.61, 0.2))
        axs[r, 0].set_title(title)
        axs[r, 0].set_xlabel("image error against the known-answer images (TV, median over 237 steps)")
        y = np.arange(len(rows))[::-1]
        ax = axs[r, 1]
        ax.barh(y, errs, height=0.55, color=[FAINT] + [INK] * (len(errs) - 1), zorder=3)
        ax.axvline(errs[0], color=MUTED, lw=1, ls="--", zorder=4)
        for e, yy in zip(errs, y):
            ax.text(e + 0.03, yy, f"{e:.2f}", va="center", fontsize=7.2, color=MUTED)
        ax.set_yticks(y, [""] * len(y))
        ax.set_xlim(0, 1.7)
        ax.set_xlabel("input error vs the truth (rms, prior σ)")
        ax.set_title("Distance from the true inputs")
        _clean(ax)
    _legend(fig, y=-0.005)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.94, bottom=0.12)
    fig.savefig(OUT / "ident_recovery.png", dpi=170)
    plt.close(fig)


def fig_images(plt):
    from stageEFG_notebook_figures import _crop, _img
    p = OUT / "ident_renders.npz"
    if not p.exists():
        print("images: no renders yet (run 'render')")
        return
    cache = np.load(p)
    meta = json.loads((OUT / "ident_renders_meta.json").read_text())
    rows = [("Measured", None, None)]
    for b, (lab, _, _) in enumerate(IMG_FITS):
        rows += [(f"{lab}:\nsurrogate", b, "cnf"), ("Bmad at the\nsame settings", b, "bmad")]
    sign = {"16022": "−90°", "16029": "+90°"}
    fig = plt.figure(figsize=(7.4, 8.8))
    gs = fig.add_gridspec(len(rows), len(FRAME_RUNS), left=0.27, right=0.99, top=0.94, bottom=0.01, hspace=0.07,
                          wspace=0.05)
    for c, run in enumerate(FRAME_RUNS):
        real = cache[f"real_{run}"]
        sl = _crop([real] + [cache[f"b{b}_{k}_{run}"] for _, b, k in rows[1:]])
        vmax = float(np.percentile(real, 99.7))
        for r, (lab, b, k) in enumerate(rows):
            ax = fig.add_subplot(gs[r, c])
            if b is None:
                _img(ax, real[sl], vmax)
                ax.set_title(f"E331 run {run}\nstep {meta['steps'][run]}, TCAV {sign[run]}", fontsize=8.6,
                             loc="center", color=INK, fontweight="bold")
            else:
                _img(ax, cache[f"b{b}_{k}_{run}"][sl], vmax, f"TV {meta['tv'][f'b{b}_{k}_{run}']:.2f}")
            if c == 0:
                ax.text(-0.05, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=8.0,
                        color=INK if k != "bmad" else MUTED, fontweight="bold" if b is None else "normal",
                        linespacing=1.25)
    fig.savefig(OUT / "ident_images.png", dpi=160)
    plt.close(fig)


def figures():
    plt = _style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_sensitivity(plt)
    fig_real(plt)
    fig_recovery(plt)
    fig_images(plt)
    print(f"-> {OUT}/ident_*.png")


if __name__ == "__main__":
    {"render": render, "figures": figures}[sys.argv[1]]()
