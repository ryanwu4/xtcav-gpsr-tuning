"""Figure for the mover step-size study: per mover axis, the response of its measured quantity to a step h (rms over
rows / slices, mean shift removed), surrogate at every state (lines), the linear prediction from the reference slope
(dashed, E300 middle state), Bmad at its state (points), and the noise of N = 50 / 200 shots per setting (bands:
the response a +-h pair must exceed, 5 sqrt(2) sigma / sqrt(N), for a 10 % slope).

  python scripts/stageG_mover_step_figure.py --tag v1 [--bmad s2e_moverfd_E300_2026-11-26] [--shots 100] [--mark 200] [--out PNG]
-> results/stageG/mover_jacobian/step_response_<tag>.png (or --out)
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

QTY = {"x": ("scr_curve", "DTOTR2 x per energy row, shape [screen um]"), "y": ("ip_slice_y", "IP y per energy slice, shape [um]")}


def state_label(st):
    if st["state"] == "golden":
        return "design (golden)"
    return f"{st['state'][:4]} fit, {st['spacing_um']:.0f} um spacing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--bmad", default=None)
    ap.add_argument("--shots", default="50,200", help="shots per setting for the noise lines, comma separated")
    ap.add_argument("--mark", type=float, default=None, help="draw a vertical line at this step [um]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    shots = [int(v) for v in a.shots.split(",")]
    styles = dict(zip(shots, ("-.", ":", (0, (6, 2)))))
    jac = json.loads((D / f"jacobian_{a.tag}.json").read_text())
    noise = json.loads((D / "noise.json").read_text())
    bm = json.loads((D / f"bmadfd_{a.bmad}.json").read_text()) if a.bmad else None
    movers = jac["movers"]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.8), constrained_layout=True)
    shade = {"E300": plt.cm.Oranges, "E331": plt.cm.Purples}          # one hue per fit, darker = larger spacing
    count = {}
    colors = []
    for st in jac["states"]:
        fam = "golden" if st["state"] == "golden" else st["state"][:4]
        count[fam] = count.get(fam, 0) + 1
        colors.append("0.45" if fam == "golden" else shade[fam](0.35 + 0.25 * count[fam]))
    for ax, mv in zip(axs.T.ravel(), movers):
        plane = mv.split("_")[1][0]
        nm, label = QTY[plane]
        for st, c in zip(jac["states"], colors):
            keys, f0 = st["keys"], np.array(st["f0"])
            m0 = measures(keys, f0)
            hs, rs = [], []
            for s in sorted((s for s in st["steps"] if s["mover"] == mv and s["sign"] == 1 and s["f"] is not None), key=lambda s: s["h_um"]):
                hs.append(s["h_um"])
                rs.append(rms(change(nm, m0[nm], measures(keys, np.array(s["f"]))[nm])))
            ax.plot(hs, rs, "-", color=c, lw=1.3, label=state_label(st))
            if st["state"] == "E300_sp200":
                J = np.array(st["J_per_um"])[:, movers.index(mv)]
                jv = change(nm, np.zeros_like(measures(keys, J)[nm]), measures(keys, J)[nm])
                hh = np.array([10, 1000])
                ax.plot(hh, rms(jv) * hh, "--", color="k", lw=0.8, label="linear prediction (E300 fit, 196 um)")
        if bm is not None:
            keys = bm["keys"]
            base = next(r for r in bm["rows"] if r["delta_key"] is None)
            m0 = measures(keys, np.array(base["f"]))
            pts = sorted((r for r in bm["rows"] if r["delta_key"] == mv and r["delta_sign"] == 1 and r["f"] is not None), key=lambda r: r["delta_um"])
            ax.plot([r["delta_um"] for r in pts], [rms(change(nm, m0[nm], measures(keys, np.array(r["f"]))[nm])) for r in pts],
                    "o", color="C3", ms=6, label="Bmad (E300 fit, 196 um)")
        for ses, col in (("E300", "goldenrod"), ("E331", "mediumorchid")):
            sig = noise_sigma(noise, ses).get(nm, float("nan"))
            if not np.isfinite(sig) or (ses == "E331" and nm.startswith("ip_")):   # IP noise: E300 BPMs only
                continue
            for N, ls in styles.items():                   # one-sided response h|J| needed for a 10 % slope from +-h
                ax.axhline(5 * np.sqrt(2) * sig / np.sqrt(N), color=col, ls=ls, lw=1.6,
                           label=f"needed for a 10 % slope, {ses} noise, {N} shots" if mv in ("S1EL_xOffset", "S1EL_yOffset") else None)
        if a.mark:
            ax.axvline(a.mark, color="k", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{mv.split('_')[0]} {plane}: {label.split(',')[0]}", fontsize=10)
        ax.set_xlabel("step h [um] (response at +h; the pair also goes to -h)")
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3, which="both")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="outside lower center", ncol=4)
    nlines = ", ".join(f"{N} shots per setting {nm_}" for N, nm_ in zip(styles, ("dash-dot", "dotted", "dashed")))
    fig.suptitle("Sextupole-mover step response: surrogate states (lines), linear prediction (black dashed), Bmad at the E300 "
                 "fit state (red points).\nHorizontal lines: the response a step of a +-h pair needs for a 10 % slope "
                 f"({nlines}; gold E300 noise, violet E331 noise; IP noise from E300 only)"
                 + (f". Dotted vertical: {a.mark:.0f} um" if a.mark else ""), fontsize=10)
    out = Path(a.out) if a.out else D / f"step_response_{a.tag}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
