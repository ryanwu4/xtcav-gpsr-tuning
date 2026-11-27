"""Notebook figures for the mover step-size study (plain labels):
  example  what a +-200 um step does to the measured curves at the E300 middle state, against the noise of 100 shots
  window   per mover axis: the noise-limited smallest step (100 shots per setting) and the linear range, per state
  bmad     surrogate against Bmad at the E300 middle state: slopes, and Bmad's own linearity

  python scripts/stageG_mover_step_notebook_figs.py --tag v1 --bmad s2e_moverfd_E300_2026-11-26 --out DIR --prefix 2026-11-26_mover
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from stageG_mover_step_report import D, change, measures, noise_sigma, rms  # noqa: E402

N_SHOTS = 100
H_REC = 200
PRIMARY = {"x": "scr_curve", "y": "ip_slice_y"}
QLABEL = {"scr_curve": "DTOTR2 x per energy row", "scr_align": "DTOTR2 drive - witness x",
          "ip_slice_x": "IP x per energy slice", "ip_align_x": "IP drive - witness x",
          "ip_slice_y": "IP y per energy slice", "ip_align_y": "IP drive - witness y"}
IN_PLANE = {"x": ("scr_curve", "scr_align", "ip_slice_x", "ip_align_x"), "y": ("ip_slice_y", "ip_align_y")}
FAMILY_COLOR = {"golden": "0.45", "E300": "C1", "E331": "C4"}


def plane(mv):
    return mv.split("_")[1][0]


def mlabel(mv):
    return f"{mv.split('_')[0]} {plane(mv)}"


def slabel(st):
    if st["state"] == "golden":
        return "design (golden)"
    return f"{st['state'][:4]} fit, {st['spacing_um']:.0f} um spacing"


def family(name):
    return "golden" if name == "golden" else name[:4]


def step(st, mv, h, sign):
    return next(np.array(s["f"]) for s in st["steps"] if s["mover"] == mv and s["h_um"] == h and s["sign"] == sign)


def fig_example(jac, noise, out):
    st = next(s for s in jac["states"] if s["state"] == "E300_sp200")
    keys, f0 = st["keys"], np.array(st["f0"])
    m0 = measures(keys, f0)
    sig = noise_sigma(noise, "E300")
    panels = [("S2EL_xOffset", "strongest x mover"), ("S1ER_xOffset", "weakest x mover"),
              ("S1ER_yOffset", "strongest y mover here"), ("S2EL_yOffset", "weakest y mover here")]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for ax, (mv, what) in zip(axs.ravel(), panels):
        nm = PRIMARY[plane(mv)]
        for sign, c in ((1, "C0"), (-1, "C3")):
            d = change(nm, m0[nm], measures(keys, step(st, mv, H_REC, sign))[nm])
            ax.plot(np.arange(len(d)), d, "o-", color=c, ms=4, label=f"{'+' if sign > 0 else '-'}{H_REC} um")
        band = np.sqrt(2) * sig[nm] / np.sqrt(N_SHOTS)
        ax.axhspan(-band, band, color="0.8", label=f"noise of a measured change, {N_SHOTS} shots per setting (1 sigma)")
        ax.axhline(0, color="k", lw=0.6)
        if nm == "scr_curve":
            ax.set_xlabel("screen row along the energy axis (24 rows over the two bunches)")
            ax.set_ylabel("change of x on DTOTR2 [screen um]\n(mean shift removed)")
        else:
            ax.set_xlabel("energy slice, low to high energy (16 slices over both bunches)")
            ax.set_ylabel("change of y at the IP [um]\n(mean shift removed)")
        ax.set_title(f"{mlabel(mv)} ({what}): {QLABEL[nm]}", fontsize=10)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(f"What a +-{H_REC} um mover step does at the E300 fit state (196 um spacing), surrogate", fontsize=11)
    fig.savefig(out, dpi=110)


def fig_window(jac, rep, noise, out):
    movers = jac["movers"]
    order = [m for m in movers if plane(m) == "x"] + [m for m in movers if plane(m) == "y"]
    fig, ax = plt.subplots(figsize=(10, 6.6), constrained_layout=True)
    ylab = []
    for i, mv in enumerate(order[::-1]):
        nm = PRIMARY[plane(mv)]
        hmins, hlins = [], []
        for k, st in enumerate(jac["states"]):
            r = rep["states"][st["state"]][f"{mv}|{nm}"]
            hmin = r["h_min_central_N50"] * np.sqrt(50 / N_SHOTS)
            fam = family(st["state"])
            hmins.append(hmin)
            hlins.append(r["h_lin_central"])
            ax.plot(hmin, i + 0.12, "o", color=FAMILY_COLOR[fam], ms=5, alpha=0.85)
            ax.plot(r["h_lin_central"] * (1 + 0.025 * (k - 3)), i - 0.12, "v", color=FAMILY_COLOR[fam], ms=6, alpha=0.85)
        lo, hi = max(hmins), min(hlins)
        ax.plot([lo, hi], [i, i], "-", color="C2" if hi >= lo else "C3", lw=7, alpha=0.35, solid_capstyle="butt")
        if min(hlins) >= 1000:
            ax.annotate("", xy=(1450, i), xytext=(1000, i), arrowprops=dict(arrowstyle="->", color="C2", alpha=0.6))
        ylab.append(f"{mlabel(mv)}\n{QLABEL[nm]}")
    ax.axvline(H_REC, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(10, 1600)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(ylab, fontsize=8)
    ax.set_xlabel("step h [um] (the pair goes to +h and -h)")
    ax.grid(alpha=0.3, which="both", axis="x")
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILY_COLOR[f], label=f"smallest step for a 10 % slope, {lab}")
               for f, lab in (("E300", "E300 fit states"), ("E331", "E331 fit states"), ("golden", "design state"))]
    handles += [plt.Line2D([], [], marker="v", ls="", color="0.3", label="largest step with slope error <= 10 % (1 mm = largest tried)"),
                plt.Line2D([], [], color="C2", lw=7, alpha=0.35, label="steps that satisfy both at every state"),
                plt.Line2D([], [], color="k", ls="--", lw=1, label=f"recommended +-{H_REC} um")]
    fig.legend(handles=handles, fontsize=8, loc="outside lower center", ncol=2)
    ax.set_title(f"Usable step per mover axis: {N_SHOTS} shots per setting, +-h pairs, surrogate at 7 states", fontsize=11)
    fig.savefig(out, dpi=110)


def fig_bmad(jac, bm, out):
    movers = jac["movers"]
    st = next(s for s in jac["states"] if s.get("row") == bm["model_row"])
    sk, bk = st["keys"], bm["keys"]
    base = next(r for r in bm["rows"] if r["delta_key"] is None)
    b0 = measures(bk, np.array(base["f"]))
    by = {(r["delta_key"], r["delta_um"], r["delta_sign"]): np.array(r["f"]) for r in bm["rows"] if r["delta_key"] and r["f"] is not None}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    for mv in movers:
        for nm in QLABEL:
            sb = rms(change(nm, measures(bk, by[(mv, 50.0, -1)])[nm], measures(bk, by[(mv, 50.0, 1)])[nm])) / 100 * 100
            ss = rms(change(nm, measures(sk, step(st, mv, 50, -1))[nm], measures(sk, step(st, mv, 50, 1))[nm])) / 100 * 100
            inp = nm in IN_PLANE[plane(mv)]
            col = "C0" if plane(mv) == "x" else "C3"
            a1.plot(sb, ss, "o" if inp else "x", color=col, ms=6 if inp else 5, alpha=0.9 if inp else 0.6)
        nm = PRIMARY[plane(mv)]
        ref = change(nm, measures(bk, by[(mv, 50.0, -1)])[nm], measures(bk, by[(mv, 50.0, 1)])[nm]) / 100
        hs, es = [], []
        for h in (150.0, 400.0, 1000.0):
            c = change(nm, measures(bk, by[(mv, h, -1)])[nm], measures(bk, by[(mv, h, 1)])[nm]) / (2 * h)
            hs.append(h)
            es.append(100 * rms(c - ref) / rms(ref))
        a2.plot(hs, es, "o-", color="C0" if plane(mv) == "x" else "C3", alpha=0.8)
    lim = [0.01, 600]
    a1.plot(lim, lim, "k-", lw=0.8)
    a1.fill_between(lim, [v / 1.2 for v in lim], [v * 1.2 for v in lim], color="0.85")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(lim); a1.set_ylim(lim)
    a1.set_xlabel("Bmad response per 100 um (+-50 um pair)")
    a1.set_ylabel("surrogate response per 100 um (+-50 um pair)")
    a1.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="C0", label="x movers, x quantities"),
                       plt.Line2D([], [], marker="o", ls="", color="C3", label="y movers, y quantities"),
                       plt.Line2D([], [], marker="x", ls="", color="0.4", label="cross-plane (incl. y movers on DTOTR2)"),
                       plt.Rectangle((0, 0), 1, 1, color="0.85", label="within 20 %")], fontsize=8, loc="upper left")
    a1.set_title("Response size, all 8 axes x 6 measured quantities", fontsize=10)
    a1.grid(alpha=0.3, which="both")
    a2.axhline(10, color="k", ls="--", lw=0.8)
    a2.text(160, 10.5, "10 %", fontsize=8)
    a2.set_xscale("log")
    a2.set_xticks([150, 400, 1000], ["150", "400", "1000"])
    a2.minorticks_off()
    a2.set_xlabel("step h [um] (the pair goes to +h and -h)")
    a2.set_ylabel("Bmad slope change against its +-50 um slope [%]")
    a2.set_ylim(0, 12)
    a2.legend(handles=[plt.Line2D([], [], marker="o", color="C0", label="x movers: DTOTR2 x per energy row"),
                       plt.Line2D([], [], marker="o", color="C3", label="y movers: IP y per energy slice")],
              fontsize=8, loc="center left")
    a2.set_title("Bmad's own linearity (one line per mover axis)", fontsize=10)
    a2.grid(alpha=0.3, which="both")
    fig.suptitle(f"Surrogate against Bmad at the E300 fit state (run {bm['run']} step {bm['step']}, 196 um spacing)", fontsize=11)
    fig.savefig(out, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--bmad", required=True)
    ap.add_argument("--out", default=str(D))
    ap.add_argument("--prefix", default="mover")
    a = ap.parse_args()
    jac = json.loads((D / f"jacobian_{a.tag}.json").read_text())
    rep = json.loads((D / f"report_{a.tag}.json").read_text())
    noise = json.loads((D / "noise.json").read_text())
    bm = json.loads((D / f"bmadfd_{a.bmad}.json").read_text())
    out = Path(a.out)
    fig_example(jac, noise, out / f"{a.prefix}_example.png")
    fig_window(jac, rep, noise, out / f"{a.prefix}_window.png")
    fig_bmad(jac, bm, out / f"{a.prefix}_bmad.png")
    print(out)


if __name__ == "__main__":
    main()
