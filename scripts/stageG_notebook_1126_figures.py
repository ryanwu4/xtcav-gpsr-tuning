"""Figures of the notebook entry of 2026-11-26 (state fits repeated with the no-latent surrogate: several starts, a
joint E300 + E331 fit, Bmad checks). Reads result files only (fit results, probe scores, the TCAV-off evaluations of
scripts/stageG_gap_off.py, stageG_gap_off_fit.py and stageG_gap_off_measured.py); nothing is fitted or rendered.

  python scripts/stageG_notebook_1126_figures.py [NAME ...]
-> results/stageG/figures/nb1126_<name>.png for
   loss_vs_bmad     surrogate image loss at the end of each fit against Bmad's image distance at the same state
   schedule         the fit's data term along the fit: one schedule of 240 iterations against two of 120
   sign             E331 scores per run by streak sign, surrogate and Bmad
   tilt_scan        TCAV-off tilt of x over energy against the L2 scan: measured, Bmad, surrogate
   off_measured     measured TCAV-off images of run 16035 along its scan
   off_models       measured, Bmad and surrogate TCAV-off images at four rows of run 16021 (restart 2's state)
   ladder           11-27: per day, fits of 240 iterations with fewer machine inputs free, surrogate and Bmad
   converge         11-27: E331 starts after one and two schedules, image loss against Bmad
   gap              11-27: per run, the measurement floor against the surrogate's and Bmad's distance at the reference states
   gallery          streaked images of a +90 and a -90 run at restart 2's state (needs scripts/stageG_probe_gallery.py's output)
The two figures of the fitted inputs by start are scripts/stageG_fit_states_figure.py's.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FITS, GAP, OUT = REPO / "results/stageE/fits", REPO / "results/stageG/gap", REPO / "results/stageG/figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
N = "_H_long_nolatent_norowcorr_"
JOINT = "E300+E331_H_long_nolatent_norowcorr_common12"
PN = "s2e_efb_probe_{}_nolatent_norowcorr_{}"
PX_UM = 30.5


def fit(tag):
    d = json.loads((FITS / f"{tag}.json").read_text())
    return d, min(d["fits"], key=lambda q: q["final_img_loss"])


def probe(name):
    p = REPO / "data" / name / "score.json"
    if not p.exists():
        return None
    return [r for r in json.loads(p.read_text())["rows"] if r.get("point", "fit") == "fit" and r.get("tv_bmad_fit") is not None]


def style(ax, grid=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    if grid:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"nb1126_{name}.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote results/stageG/figures/nb1126_{name}.png")


# ----------------------------------------------------------------------------- loss against Bmad
def loss_vs_bmad():
    S = {"E300": [("prior start, 120 iterations", "prior", "prior", BLUE, "o"), ("random start 1, 120", "r1", "r1", ORANGE, "D"),
                  ("random start 2, 120", "r2", "r2", ORANGE, "D"), ("random start 3, 120", "r3", "r3", ORANGE, "D"),
                  ("older-state start", "from_old", "from_old", BLUE, "o")],
         "E331": [("prior start, 120 iterations", "prior", "prior", BLUE, "o"), ("prior start, 240", "prior_cont", "prior_cont", BLUE, "o"),
                  ("random start 1, 120", "r1", "r1", ORANGE, "D"), ("random start 2, 120", "r2", "r2", ORANGE, "D"),
                  ("random start 3, 120", "r3", "r3", ORANGE, "D"), ("older-state start", "from_old", "from_old", BLUE, "o")]}
    OLD = {"E300": "s2e_efb_probe_E300_norowcorr", "E331": "s2e_efb_probe_E331_norowcorr"}
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), facecolor=SURFACE)
    for ax, ses in zip(axs, ("E300", "E331")):
        style(ax)
        pts = []
        for lab, ft, pr, c, mk in S[ses]:
            rows = probe(PN.format(ses, pr))
            if rows is None:
                continue
            pts.append((lab, fit(ses + N + ft)[1]["per_session_img"][ses], float(np.median([r["tv_bmad_fit"] for r in rows])), c, mk))
        rows = probe(f"s2e_efb_probe_{ses}_nolatent_joint_common12")
        jl = json.loads((REPO / "results/stageG/parts" / f"{ses}_from_{JOINT}.json").read_text())["all"]   # the joint state evaluated as a single-day fit is (stageG_state_parts.py)
        pts.append(("joint fit, 12 inputs shared", jl, float(np.median([r["tv_bmad_fit"] for r in rows])), GREEN, "s"))
        for lab, x, y, c, mk in pts:
            ax.scatter([x], [y], s=62, color=c, marker=mk, edgecolor=SURFACE, linewidth=1.2, zorder=3)
            off, ha = ((-7, 6), "right") if ses == "E331" and lab == "prior start, 240" else ((7, 6), "left") if lab.startswith("joint") else ((7, 4), "left")
            ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=8, color=INK)
        old = float(np.median([r["tv_bmad_fit"] for r in probe(OLD[ses])]))
        ax.axhline(old, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        xs = [p[1] for p in pts]
        ax.set_xlim(min(xs) - (0.62 if ses == "E331" else 0.15) * (max(xs) - min(xs)), max(xs) + 0.55 * (max(xs) - min(xs)))
        ax.annotate("fit with the older surrogate, in Bmad", (ax.get_xlim()[1], old), xytext=(-4, -11 if ses == "E331" else 4), textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_xlabel("surrogate's image loss at the end of the fit", fontsize=9)
        ax.set_ylabel("Bmad at the fitted state: image distance to the measurement", fontsize=9)
        ax.set_title(f"{ses}", fontsize=11, loc="left", color=INK)
    fig.suptitle("Does a lower image loss in the surrogate mean a better state in Bmad?", fontsize=11.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "loss_vs_bmad")


# ----------------------------------------------------------------------------- schedules
def hist(tag):
    h = fit(tag)[1]["img_hist"]
    return [x if isinstance(x, (int, float)) else (sum(x.values()) if isinstance(x, dict) else x[0]) for x in h]


def schedule():
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), facecolor=SURFACE, sharey=True)
    a = axs[0]
    style(a)
    two, one = hist("E300" + N + "r1") + hist("E300" + N + "r1_cont"), hist("E300" + N + "r1_iters240")
    it = np.arange(1, 241)
    a.plot(it, two, color=BLUE, lw=2, label="two schedules of 120 iterations")
    a.plot(it, one, color=ORANGE, lw=2, label="one schedule of 240 iterations")
    a.axvline(120.5, color=GRID, lw=1.2)
    a.annotate("step size reset", (121, 0.80), xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2)
    a.set_title("E300, random start 1: the same end either way", fontsize=10.5, loc="left", color=INK)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    b = axs[1]
    style(b)
    for k, c in (("r1", BLUE), ("r2", ORANGE), ("r3", GREEN)):
        b.plot(it, hist("E300" + N + k) + hist("E300" + N + k + "_cont"), color=c, lw=2, label=f"random start {k[1]}")
    b.plot(it, hist("E300" + N + "prior") + hist("E300" + N + "prior_cont"), color=INK2, lw=1.4, ls=(0, (4, 3)), label="prior start")
    b.axvline(120.5, color=GRID, lw=1.2)
    b.set_title("E300, two schedules: starts 2 and 3 have not arrived", fontsize=10.5, loc="left", color=INK)
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axs:
        ax.set_ylim(0.46, 0.9)
        ax.set_xlim(0, 242)
        ax.set_xlabel("iteration", fontsize=9)
    a.set_ylabel("data term during the fit\n(image loss + charge-split and streak-off terms)", fontsize=9)
    fig.tight_layout()
    save(fig, "schedule")


# ----------------------------------------------------------------------------- streak sign
def sign():
    sel = json.loads((REPO / "results/stageE/step_selection.json").read_text())
    sg = {ds[5:]: r["sign"] for ds, r in sel.items()}
    ST = [("older\nsurrogate", "E331_H_long_limits_psdl1_gain088_pulses_norowcorr", "s2e_efb_probe_E331_norowcorr"),
          ("prior\nstart", "E331" + N + "prior_cont", PN.format("E331", "prior_cont")),
          ("older-state\nstart", "E331" + N + "from_old", PN.format("E331", "from_old")),
          ("random\nstart 1", "E331" + N + "r1_cont", PN.format("E331", "r1_cont")), ("random\nstart 2", "E331" + N + "r2_cont", PN.format("E331", "r2_cont")),
          ("random\nstart 3", "E331" + N + "r3_cont", PN.format("E331", "r3_cont")),
          ("joint fit\n240 it.", JOINT + "_iters240", "s2e_efb_probe_E331_nolatent_joint_common12_iters240")]
    ST = [x for x in ST if probe(x[2]) is not None]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2), facecolor=SURFACE, sharey=True)
    for ax, which in zip(axs, ("fit", "bmad")):
        style(ax)
        ax.grid(axis="x", visible=False)
        for j, (lab, ft, pr) in enumerate(ST):
            sm = fit(ft)[0]["score_full"]["summary"]
            rows = probe(pr)
            for s, c, dx in (("+90", BLUE, -0.14), ("-90", ORANGE, 0.14)):
                runs = [r for r in sg if sg[r] == s]
                if which == "fit":
                    v = [sm[f"E331/{r}"]["fit"]["tv"] for r in runs]
                else:
                    v = [float(np.median([q["tv_bmad_fit"] for q in rows if str(q["run"]) == r])) for r in runs]
                ax.scatter([j + dx] * len(v), v, s=30, color=c, edgecolor=SURFACE, linewidth=1.0, zorder=3,
                           label=("streak sign +90°, six runs" if s == "+90" else "streak sign −90°, six runs") if j == 0 else None)
                ax.plot([j + dx - 0.1, j + dx + 0.1], [np.mean(v)] * 2, color=c, lw=2.2, zorder=4, solid_capstyle="round")
        ax.set_xticks(range(len(ST)), [s[0] for s in ST], fontsize=7.8)
        ax.tick_params(axis="x", labelcolor=INK)
        ax.set_title("Surrogate at its fitted state against the measurement" if which == "fit" else "Bmad at the same state against the measurement",
                     fontsize=10.5, loc="left", color=INK)
    axs[0].set_ylabel("image distance to the measurement, per run\n(bar: mean of the six runs)", fontsize=9)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("E331, converged fits: every state fits the −90° runs better than the +90° runs", fontsize=11.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "sign")


# ----------------------------------------------------------------------------- tilt against the scan
def tilt_scan():
    fig = plt.figure(figsize=(11.2, 7.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])
    a = fig.add_subplot(gs[0, :])
    style(a)
    tag, pname = "E331" + N + "r2", PN.format("E331", "r2")
    pr = fit(tag)[1]["per_run"]
    piv = {k.split("/")[1]: v["pivot_scan_deg"] for k, v in pr.items()}
    m = json.loads((GAP / "off_measured_16035.json").read_text())["rows"]
    a.axhline(0, color=INK2, lw=0.8)
    a.plot([r["scan_deg"] - piv["16035"] for r in m], [r["shear"] for r in m], color=INK, lw=1.6, marker="o", ms=3.5, label="measured, run 16035 (all 61 steps)")
    z = np.load(REPO / "results/stageE/16035/targets_rowref_none_streak0.6.npz")
    sc = {i: float(v) for i, v in enumerate(z["scan_vals_deg"])}
    rf = json.loads((GAP / f"off_fit_{tag}.json").read_text())
    rf = rf["rows"] if isinstance(rf, dict) else rf
    r35 = sorted([r for r in rf if str(r["run"]) == "16035"], key=lambda r: sc[r["step"]])
    a.plot([sc[r["step"]] - piv["16035"] for r in r35], [r["surr_shear"] for r in r35], color=ORANGE, lw=1.8, marker="D", ms=4, label="surrogate, the fitted steps of run 16035")
    rp = json.loads((GAP / f"off_{pname}.json").read_text())["rows"]
    r21 = sorted([r for r in rp if r["run"] == "16021"], key=lambda r: r["scan_deg"])
    a.plot([r["scan_deg"] - piv["16021"] for r in r21], [r["bmad_shear"] for r in r21], color=BLUE, lw=1.8, marker="s", ms=4, label="Bmad, steps of run 16021 at the same distance")
    a.plot([r["scan_deg"] - piv["16021"] for r in r21], [r["surr_shear"] for r in r21], color=ORANGE, lw=1.2, ls=(0, (4, 3)), marker="D", ms=3, mfc=SURFACE, label="surrogate, the same steps of run 16021")
    lo, hi = min(sc[r["step"]] for r in r35) - piv["16035"], max(sc[r["step"]] for r in r35) - piv["16035"]
    a.axvspan(lo, hi, color=GRID, alpha=0.6, lw=0, zorder=0)
    a.annotate("steps in the fit", ((lo + hi) / 2, -1080), ha="center", fontsize=8, color=INK2)
    a.axvline(0, color=INK2, lw=0.8, ls=(0, (2, 3)))
    a.annotate("BC14 bunch-length peak", (0, -1080), xytext=(-5, 0), textcoords="offset points", ha="right", fontsize=8, color=INK2)
    a.set_xlabel("L2 scan, distance from the BC14 bunch-length peak (deg)", fontsize=9)
    a.set_ylabel("tilt of x over the beam's energy extent (µm on the screen)", fontsize=9)
    a.set_title("E331 (random start 2's state): the measured tilt changes by 1.8 mm along the scan; neither model follows it", fontsize=10.5, loc="left", color=INK)
    a.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    a.set_ylim(-1180, 1300)
    rows = json.loads((GAP / "off_s2e_efb_probe_E300_nolatent_joint_common12.json").read_text())["rows"]
    for j, run in enumerate(("15668", "15671", "15673")):
        b = fig.add_subplot(gs[1, j])
        style(b)
        rr = sorted([r for r in rows if r["run"] == run], key=lambda r: r["scan_deg"])
        x = [r["scan_deg"] for r in rr]
        b.axhline(0, color=INK2, lw=0.8)
        b.plot(x, [r["meas_shear"] for r in rr], color=INK, lw=1.6, marker="o", ms=3.5, label="measured")
        b.plot(x, [r["bmad_shear"] for r in rr], color=BLUE, lw=1.8, marker="s", ms=3.5, label="Bmad")
        b.plot(x, [r["surr_shear"] for r in rr], color=ORANGE, lw=1.8, marker="D", ms=3.5, label="surrogate")
        b.set_title(f"E300 run {run} (joint fit's state)", fontsize=10, loc="left", color=INK)
        b.set_xlabel("L2 scan value (deg)", fontsize=9)
        b.set_ylim(-640, 220)
        if j == 0:
            b.set_ylabel("tilt (µm on the screen)", fontsize=9)
            b.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "tilt_scan")


# ----------------------------------------------------------------------------- TCAV-off images
def pm(t):
    return t.replace("-", "−")


def box(ims, pad=8):
    s = np.sum([im / im.sum() for im in ims], axis=0)
    r, c = np.where(s.sum(1) > 0.004 * s.sum(1).max())[0], np.where(s.sum(0) > 0.004 * s.sum(0).max())[0]
    return max(r[0] - pad, 0), min(r[-1] + pad, s.shape[0]), max(c[0] - pad, 0), min(c[-1] + pad, s.shape[1])


def show(ax, im, bx):
    r0, r1, c0, c1 = bx
    ax.imshow(im[r0:r1, c0:c1], aspect="auto", cmap="viridis", origin="lower", interpolation="antialiased")   # model orientation: higher row = higher energy
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def off_measured():
    z = np.load(REPO / "results/stageE/16035/targets_rowref_none_streak0.6.npz")
    m = {r["step"]: r for r in json.loads((GAP / "off_measured_16035.json").read_text())["rows"]}
    piv = fit("E331" + N + "r2")[1]["per_run"]["E331/16035"]["pivot_scan_deg"]
    steps = [0, 8, 14, 24, 36, 48, 60]
    ims = [z["off_images"][i][::-1].astype(float) for i in steps]
    bx = box(ims, pad=22)
    fig, axs = plt.subplots(1, len(steps), figsize=(1.75 * len(steps), 3.2), facecolor=SURFACE)
    for ax, i, im in zip(axs, steps, ims):
        show(ax, im, bx)
        d = float(z["scan_vals_deg"][i]) - piv
        ax.set_title(pm(f"{d:+.1f}° from the\nBC14 peak"), fontsize=8.5, color=INK)
        ax.set_xlabel(pm(f"tilt {m[i]['shear']:+.0f} µm"), fontsize=8.5, color=INK)
    axs[0].set_ylabel("energy  →\n(drive bunch above the witness)", fontsize=8.5, color=INK2)
    fig.suptitle("E331 run 16035, streak cavity off, measured: x (horizontal) against energy (vertical) along the L2 scan", fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "off_measured")


def off_models():
    pname = PN.format("E331", "r2")
    rows = [r for r in json.loads((GAP / f"off_{pname}.json").read_text())["rows"] if "meas_bend_rms" in r]
    z = np.load(GAP / f"off_{pname}.npz")
    piv = fit("E331" + N + "r2")[1]["per_run"]["E331/16021"]["pivot_scan_deg"]
    idx = sorted([k for k, r in enumerate(rows) if r["run"] == "16021"], key=lambda k: -rows[k]["scan_deg"])
    pick = [idx[int(round(q))] for q in np.linspace(0, len(idx) - 1, 4)]
    bx = box([z[k][i] for k in ("meas", "bmad", "surr") for i in pick])
    fig, axs = plt.subplots(3, 4, figsize=(9.6, 6.6), facecolor=SURFACE)
    for j, i in enumerate(pick):
        for a, (key, lab) in zip(axs[:, j], (("meas", "measured\n(run 16035 at this distance)"), ("bmad", "Bmad"), ("surr", "surrogate"))):
            show(a, z[key][i], bx)
            d = z["d_" + key][i]
            ok = np.isfinite(d)
            col = (z[key][i].sum(0) * np.arange(z[key][i].shape[1])).sum() / z[key][i].sum()
            a.plot(col + d[ok] - np.nanmean(d) - bx[2], np.arange(len(d))[ok] - bx[0], color="white", lw=0.9)
            a.set_xlim(-0.5, bx[3] - bx[2] - 0.5), a.set_ylim(-0.5, bx[1] - bx[0] - 0.5)
            if j == 0:
                a.set_ylabel(lab, fontsize=9, color=INK)
            a.set_xlabel(pm(f"tilt {rows[i][key + '_shear']:+.0f} µm"), fontsize=8.5, color=INK)
        axs[0, j].set_title(pm(f"{rows[i]['scan_deg'] - piv:+.1f}° from the BC14 peak"), fontsize=9, color=INK)
    fig.suptitle("E331, streak cavity off, steps of run 16021 at random start 2's state (energy increases upward; white: x centre per energy row)", fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "off_models")


def gallery():
    """Streaked images of one +90 and one -90 run at random start 2's state (rendered by scripts/stageG_probe_gallery.py
    s2e_efb_probe_E331_nolatent_norowcorr_r2 --steps 4 --runs 16030 16032)."""
    g = OUT / "gallery_s2e_efb_probe_E331_nolatent_norowcorr_r2"
    rows = json.loads(g.with_suffix(".json").read_text())["rows"]
    z = np.load(g.with_suffix(".npz"))
    pr = fit("E331" + N + "r2")[1]["per_run"]
    order = sorted(range(len(rows)), key=lambda k: (rows[k]["run"], -(rows[k]["scan_deg"] - pr[f"E331/{rows[k]['run']}"]["pivot_scan_deg"])))
    ims = {k: [z[k][i] / z[k][i].sum() for i in order] for k in ("real", "cnf", "bmad")}
    bx = box([im for k in ims for im in ims[k]], pad=16)
    fig, axs = plt.subplots(3, len(order), figsize=(1.55 * len(order), 5.6), facecolor=SURFACE)
    for j, i in enumerate(order):
        r = rows[i]
        vmax = max(ims[k][j].max() for k in ims)
        for a, (key, lab, tv) in zip(axs[:, j], (("real", "measured", None), ("cnf", "surrogate", "tv_cnf"), ("bmad", "Bmad", "tv_bmad"))):
            r0, r1, c0, c1 = bx
            a.imshow(ims[key][j][r0:r1, c0:c1], aspect="auto", cmap="viridis", origin="lower", vmin=0, vmax=vmax, interpolation="antialiased")
            a.set_xticks([]), a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if j == 0:
                a.set_ylabel(lab, fontsize=9, color=INK)
            if tv:
                a.set_xlabel(f"distance {r[tv]:.2f}", fontsize=8, color=INK)
        d = r["scan_deg"] - pr[f"E331/{r['run']}"]["pivot_scan_deg"]
        axs[0, j].set_title(pm(f"run {r['run']}, {'+90°' if r['slot'] == 0 else '-90°'}\n{d:+.1f}° from the peak"), fontsize=8, color=INK)
    fig.suptitle("E331 streaked images at random start 2's state: a +90° run (left four) and a −90° run (right four); time horizontal, energy vertical; L2 in degrees from the BC14 bunch-length peak",
                 fontsize=9.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "gallery")


# ----------------------------------------------------------------------------- 11-27: restricted fits and convergence
JT = JOINT + "_iters240"


def img_single(tag):
    """image loss of a single-day state as single-day fits are evaluated: the fit file's own for a single-day fit, the
    evaluation of scripts/stageG_state_parts.py for a joint fit's half (the joint fit weights the days together)"""
    p = REPO / "results/stageG/parts" / f"{tag}.json"
    if tag.split("_from_")[0] in ("E300", "E331") and "_from_E300+E331" in tag:
        return json.loads(p.read_text())["all"] if p.exists() else None
    q = FITS / f"{tag}.json"
    return fit(tag)[1]["final_img_loss"] if q.exists() else None


def bmad(name):
    rows = probe(name)
    return float(np.median([r["tv_bmad_fit"] for r in rows])) if rows else None


LADDER = {"E300": [("no machine\ninput free", "E300" + N + "nomachine_iters240", PN.format("E300", "nomachine_iters240")),
                   ("robust\ninputs only", "E300" + N + "robustonly_iters240", PN.format("E300", "robustonly_iters240")),
                   ("principal\ndirections", "E300" + N + "prior_cont_dir05", PN.format("E300", "prior_cont_dir05")),
                   ("joint fit\n(240 it.)", "E300_from_" + JT, "s2e_efb_probe_E300_nolatent_joint_common12_iters240"),
                   ("all inputs\nfree", "E300" + N + "from_old", PN.format("E300", "from_old"))],
          "E331": [("no machine\ninput free", "E331" + N + "nomachine_iters240", PN.format("E331", "nomachine_iters240")),
                   ("robust\ninputs only", "E331" + N + "robustonly_iters240", PN.format("E331", "robustonly_iters240")),
                   ("principal\ndirections", "E331" + N + "r2_cont_dir05", PN.format("E331", "r2_cont_dir05")),
                   ("joint fit\n(240 it.)", "E331_from_" + JT, "s2e_efb_probe_E331_nolatent_joint_common12_iters240"),
                   ("all inputs\nfree", "E331" + N + "r2_cont", PN.format("E331", "r2_cont"))]}


def ladder():
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 6.6), facecolor=SURFACE)
    for i, ses in enumerate(("E300", "E331")):
        for j, (what, get) in enumerate((("surrogate's image loss (single-day evaluation)", lambda r: img_single(r[1])),
                                          ("Bmad at the fitted state: image distance to the measurement", lambda r: bmad(r[2])))):
            ax = axs[i, j]
            style(ax)
            ax.grid(axis="x", visible=False)
            vals = [get(r) for r in LADDER[ses]]
            xs = [k for k, v in enumerate(vals) if v is not None]
            ax.plot(xs, [vals[k] for k in xs], color=GRID, lw=1.2, zorder=1)
            for k in xs:
                c = INK2 if k == 0 else GREEN if k == 4 else BLUE if k in (1, 2) else ORANGE
                ax.scatter([k], [vals[k]], s=70, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
                ax.annotate(f"{vals[k]:.3f}", (k, vals[k]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK)
            for k in range(5):
                if vals[k] is None:
                    ax.annotate("pending", (k, ax.get_ylim()[0]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=INK2)
            ax.set_xticks(range(5), [r[0] for r in LADDER[ses]], fontsize=8.2)
            ax.tick_params(axis="x", labelcolor=INK)
            ax.set_xlim(-0.5, 4.5)
            lo, hi = min(v for v in vals if v is not None), max(v for v in vals if v is not None)
            ax.set_ylim(lo - 0.18 * (hi - lo), hi + 0.22 * (hi - lo))
            ax.set_title(f"{ses}: {what}", fontsize=9.5, loc="left", color=INK)
    fig.suptitle("Fewer machine inputs free, then all of them (lower is better)", fontsize=11.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "ladder")


def converge():
    pairs = [("prior start", "prior", "prior_cont"), ("random start 1", "r1", "r1_cont"), ("random start 2", "r2", "r2_cont"),
             ("random start 3", "r3", "r3_cont")]
    fig, ax = plt.subplots(figsize=(6.6, 4.6), facecolor=SURFACE)
    style(ax)
    for lab, a, b in pairs:
        x0, y0 = img_single("E331" + N + a), bmad(PN.format("E331", a))
        x1, y1 = img_single("E331" + N + b), bmad(PN.format("E331", b))
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=GRID, lw=1.4, shrinkA=5, shrinkB=5), zorder=1)
        ax.scatter([x0], [y0], s=46, color=SURFACE, edgecolor=BLUE, linewidth=1.5, zorder=3)
        ax.scatter([x1], [y1], s=60, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        off, ha = {"prior start": ((8, -13), "left"), "random start 1": ((8, 6), "left"), "random start 2": ((8, -12), "left")}.get(lab, ((-8, -3), "right"))
        ax.annotate(lab, (x1, y1), xytext=off, textcoords="offset points", ha=ha, fontsize=8, color=INK)
    xo, yo = img_single("E331" + N + "from_old"), bmad(PN.format("E331", "from_old"))
    ax.scatter([xo], [yo], s=60, color=GREEN, marker="s", edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.annotate("older-state start", (xo, yo), xytext=(8, -3), textcoords="offset points", fontsize=8, color=INK)
    xj, yj = img_single("E331_from_" + JT), bmad("s2e_efb_probe_E331_nolatent_joint_common12_iters240")
    if xj is not None and yj is not None:
        ax.scatter([xj], [yj], s=60, color=ORANGE, marker="D", edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.annotate("joint fit, 240 it.", (xj, yj), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK)
    old = bmad("s2e_efb_probe_E331_norowcorr")
    ax.axhline(old, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(ax.get_xlim()[0] - 0.004, ax.get_xlim()[1])
    ax.annotate("older surrogate's fit, in Bmad", (ax.get_xlim()[1], old), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.scatter([], [], s=46, color=SURFACE, edgecolor=BLUE, linewidth=1.5, label="after 120 iterations")
    ax.scatter([], [], s=60, color=BLUE, edgecolor=SURFACE, label="after 240 iterations (two schedules)")
    ax.scatter([], [], s=60, color=GREEN, marker="s", edgecolor=SURFACE, label="older-state start (120 iterations from a converged state)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_xlabel("surrogate's image loss at the end of the fit", fontsize=9)
    ax.set_ylabel("Bmad at the fitted state: image distance to the measurement", fontsize=9)
    ax.set_title("E331: a second schedule improves every start in both measures", fontsize=10.5, loc="left", color=INK)
    fig.tight_layout()
    save(fig, "converge")



def gap():
    """measurement floor (shot-to-shot distance of the targets), surrogate and Bmad to the measurement per run, at the
    two reference states"""
    NONE = {"15668": "results/stageD3/15668/targets_rowref_none_streak0.6.npz", "15671": "results/stageD3/15671/targets_rowref_none_streak0.6.npz",
            "15673": "results/stageD2/15673/targets_rowref_none_streak0.6.npz"}
    sel = json.loads((REPO / "results/stageE/step_selection.json").read_text())
    sg = {ds[5:]: r["sign"] for ds, r in sel.items()}
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.5), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 12]}, sharey=True)
    for ax, ses, name in zip(axs, ("E300", "E331"), (PN.format("E300", "prior_cont_dir05"), PN.format("E331", "r2_cont"))):
        style(ax)
        ax.grid(axis="x", visible=False)
        rows = probe(name)
        runs = sorted({str(q["run"]) for q in rows}, key=lambda r: (sg.get(r, ""), r))
        for k, r in enumerate(runs):
            z = np.load(REPO / (NONE[r] if ses == "E300" else f"results/stageE/{r}/targets_rowref_none_streak0.6.npz"))
            rr = [q for q in rows if str(q["run"]) == r]
            fl = float(np.nanmean(np.asarray(z["floors_tv"], float)[sorted({int(q["step"]) for q in rr})]))
            sv = float(np.median([q["tv_cnf_fit"] for q in rr]))
            bv = float(np.median([q["tv_bmad_fit"] for q in rr]))
            ax.plot([k, k], [fl, bv], color=GRID, lw=1.4, zorder=1)
            ax.scatter([k], [fl], s=46, color=INK2, marker="_", linewidth=2.2, zorder=3, label="measurement floor (half the shots against the other half)" if k == 0 and ses == "E300" else None)
            ax.scatter([k], [sv], s=46, color=ORANGE, marker="D", edgecolor=SURFACE, linewidth=1.0, zorder=3, label="surrogate at its fitted state" if k == 0 and ses == "E300" else None)
            ax.scatter([k], [bv], s=52, color=BLUE, edgecolor=SURFACE, linewidth=1.0, zorder=4, label="Bmad at the same state" if k == 0 and ses == "E300" else None)
        lab = [r if ses == "E300" else f"{r}\n{'+90°' if sg[r] == '+90' else '−90°'}" for r in runs]
        ax.set_xticks(range(len(runs)), lab, fontsize=8)
        ax.tick_params(axis="x", labelcolor=INK)
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylim(0, 0.85)
        ax.set_title(f"{ses} reference state", fontsize=10, loc="left", color=INK)
    axs[0].set_ylabel("image distance to the measurement\n(median per run)", fontsize=9)
    fig.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=3, bbox_to_anchor=(0.005, 0.925))
    fig.suptitle("The model is four to five times the measurement's own noise away from the data", fontsize=11, x=0.01, ha="left", color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "gap")


FIGS = {"loss_vs_bmad": loss_vs_bmad, "schedule": schedule, "sign": sign, "tilt_scan": tilt_scan, "off_measured": off_measured, "off_models": off_models, "gallery": gallery, "ladder": ladder, "converge": converge, "gap": gap}

if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
