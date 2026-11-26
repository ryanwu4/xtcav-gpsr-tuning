"""Figure for the mover step-size study: per mover axis, the response of its measured quantity to a step h (rms over
rows / slices, mean shift removed), surrogate at every state (lines), the linear prediction from the reference slope
(dashed, E300 middle state), Bmad at its state (points), and the noise of N = 50 / 200 shots per setting (bands:
the response a +-h pair must exceed, 5 sqrt(2) sigma / sqrt(N), for a 10 % slope).

  python scripts/stageG_mover_step_figure.py --tag v1 [--bmad s2e_moverfd_E300_2026-11-26]
-> results/stageG/mover_jacobian/step_response_<tag>.png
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--bmad", default=None)
    a = ap.parse_args()
    jac = json.loads((D / f"jacobian_{a.tag}.json").read_text())
    noise = json.loads((D / "noise.json").read_text())
    bm = json.loads((D / f"bmadfd_{a.bmad}.json").read_text()) if a.bmad else None
    movers = jac["movers"]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(jac["states"])))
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
            ax.plot(hs, rs, "-", color=c, lw=1.3, label=st["state"])
            if st["state"] == "E300_sp200":
                J = np.array(st["J_per_um"])[:, movers.index(mv)]
                jv = change(nm, np.zeros_like(measures(keys, J)[nm]), measures(keys, J)[nm])
                hh = np.array([10, 1000])
                ax.plot(hh, rms(jv) * hh, "--", color="k", lw=0.8, label="linear (E300 mid, autodiff)")
        if bm is not None:
            keys = bm["keys"]
            base = next(r for r in bm["rows"] if r["delta_key"] is None)
            m0 = measures(keys, np.array(base["f"]))
            pts = sorted((r for r in bm["rows"] if r["delta_key"] == mv and r["delta_sign"] == 1 and r["f"] is not None), key=lambda r: r["delta_um"])
            ax.plot([r["delta_um"] for r in pts], [rms(change(nm, m0[nm], measures(keys, np.array(r["f"]))[nm])) for r in pts],
                    "o", color="C3", ms=6, label="Bmad (E300 mid)")
        for ses, col in (("E300", "C1"), ("E331", "C4")):
            sig = noise_sigma(noise, ses).get(nm, float("nan"))
            if not np.isfinite(sig) or (ses == "E331" and nm.startswith("ip_")):   # IP noise: E300 BPMs only
                continue
            for N, ls in ((50, "-"), (200, "--")):        # one-sided response h|J| needed for a 10 % slope from +-h
                ax.axhline(5 * np.sqrt(2) * sig / np.sqrt(N), color=col, ls=ls, lw=1.2,
                           label=f"10 % slope, {ses} noise, N={N}" if mv in ("S1EL_xOffset", "S1EL_yOffset") else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{mv.replace('Offset', '')}: {nm}", fontsize=10)
        ax.set_xlabel("one-sided step h [um]")
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3, which="both")
    axs[0, 0].legend(fontsize=7, loc="upper left")
    axs[1, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Sextupole-mover step response: surrogate states (lines), linear prediction (black dashed), Bmad at the E300 "
                 "middle state (red points).\nHorizontal lines: the response a step of a +-h pair needs for a 10 % slope from "
                 "N shots per setting (solid N = 50, dashed N = 200; orange E300 noise, purple E331 noise)", fontsize=10)
    out = D / f"step_response_{a.tag}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
