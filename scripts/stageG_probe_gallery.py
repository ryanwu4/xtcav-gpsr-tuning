"""Scan gallery of a Bmad probe of a single-session fit (E300 or E331): measured screen image, the surrogate at the
fitted state and Bmad at the same state, at a few fitted steps of every run (or of the runs asked for). The fit's own
model is rebuilt as the probe scorer does (stageF_score_bmad_probe.build / render); nothing is fitted. For E300 both
TCAV signs are fitted; one figure per sign.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 \\
    PYTHONPATH=$PWD/src python scripts/stageG_probe_gallery.py s2e_efb_probe_E300_e331conv [--steps 6] [--runs 15673]
-> results/stageG/figures/gallery_<probe>[_sign<k>].png and gallery_<probe>.npz (the rendered images)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
import stageF_score_bmad_probe as S  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "figures"
INK, MUTED, BLUE = "#22262E", "#6B7280", "#2a78d6"
ETA_EFF_M = 0.044                    # as stageG_notebook_1122_figures.py (energy scale bar, approximate)


def show(ax, im, vmax):
    ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax, interpolation="antialiased")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


@torch.no_grad()
def render(name, steps, only):
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda" if torch.cuda.is_available() else "cpu")
    by = {}
    for r in probe["rows"]:
        if r["point"] == "fit" and (not only or r["run"] in only):
            by.setdefault(r["run"], []).append(r)
    slots = [s for s in range(t["images"].shape[0]) if float(t["images"][s].sum()) > 0]
    recs, ims = [], {k: [] for k in ("real", "cnf", "bmad")}
    for run, rows in by.items():
        rows = sorted(rows, key=lambda r: r["scan_deg"])
        for r in [rows[int(round(i))] for i in np.linspace(0, len(rows) - 1, min(steps, len(rows)))]:
            i = pos[(r["run"], r["step"])]
            cnf = m.forward_full(rows=[i])[0]
            beam, qd, qw, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
            bmad = S.render(m, beam, qd, qw, i)[0]
            for s in slots:
                if float(t["images"][s, i].sum()) <= 0:
                    continue
                im = {"real": t["images"][s, i], "cnf": cnf[s, 0], "bmad": bmad[s, 0]}
                im = {k: v.float().cpu().numpy() for k, v in im.items()}
                for k in ims:
                    ims[k].append(im[k])
                recs.append({"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"]), "slot": int(s),
                             "tv_cnf": float(np.abs(im["cnf"] - im["real"]).sum()),
                             "tv_bmad": float(np.abs(im["bmad"] - im["real"]).sum()),
                             "tv_cnf_bmad": float(np.abs(im["cnf"] - im["bmad"]).sum())})
            print(run, r["step"], recs[-1], flush=True)
    info = {"probe": name, "fit": str(pt["fit"]), "session": m.session, "pixel_m": float(m.s.grid.pixel_m), "cal": float(S.sep_cal(m)),
            "veff_frac": float(m.veff_fraction()), "E_ref": float(m.E_ref), "slots": slots, "rows": recs}
    return info, {k: np.stack(v).astype(np.float32) for k, v in ims.items()}


def figure(info, C, slot, path):
    recs = [(k, r) for k, r in enumerate(info["rows"]) if r["slot"] == slot]
    runs = list(dict.fromkeys(r["run"] for _, r in recs))
    ncol = max(sum(r["run"] == run for _, r in recs) for run in runs)
    ny, nx = C["real"].shape[1:]
    iw = 1.9
    ih = iw * ny / nx
    gx, gy, left, top, head, bgap = 0.06, 0.05, 1.05, 1.1, 0.42, 0.26
    W = left + ncol * iw + (ncol - 1) * gx + 0.25
    H = top + len(runs) * (head + 3 * ih + 2 * gy) + (len(runs) - 1) * bgap + 0.2
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    px_z = 1e6 * info["pixel_m"] / (info["cal"] * (1.0 + info["veff_frac"]))
    px_e = info["pixel_m"] / ETA_EFF_M * info["E_ref"] * 1e-6
    sign = f", TCAV sign {slot + 1} of {len(info['slots'])}" if len(info["slots"]) > 1 else ""
    fig.text(fx(0.3), fy(H - 0.3), f"{info['session']}: {Path(info['fit']).stem}{sign}", fontsize=12, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.52),
             "Measured screen image, the surrogate at the fitted state and Bmad at the same state, along each run's fitted L2 steps.\n"
             "Time is horizontal and energy vertical (scale bars approximate). Colour scale set by the measured image of each column.\n"
             "TV = image error against the measured image (0 = identical, 2 = no overlap); S-B = surrogate against Bmad.",
             fontsize=7.8, color=MUTED, va="top", linespacing=1.4)
    y = H - top
    for b, run in enumerate(runs):
        ks = [(k, r) for k, r in recs if r["run"] == run]
        y -= head
        fig.text(fx(0.3), fy(y + 0.24), f"Run {run}", fontsize=10, fontweight="bold", va="center")
        for c, (k, r) in enumerate(ks):
            x = left + c * (iw + gx)
            fig.text(fx(x + iw / 2), fy(y + 0.04), f"scan {r['scan_deg']:+.2f}°", fontsize=7.5, color=MUTED, ha="center", va="bottom")
            vmax = float(np.percentile(C["real"][k], 99.7))
            for q, src in enumerate(("real", "cnf", "bmad")):
                ax = fig.add_axes([fx(x), fy(y - (q + 1) * ih - q * gy), fx(iw), fy(ih)])
                show(ax, C[src][k], vmax)
                if src != "real":
                    lab = f"TV {r['tv_' + src]:.2f}" + (f"   S-B {r['tv_cnf_bmad']:.2f}" if src == "bmad" else "")
                    ax.text(0.97, 0.06, lab, color="white", fontsize=6.6, ha="right", va="bottom", transform=ax.transAxes, fontweight="bold")
                if b == 0 and c == 0 and q == 0:
                    x1, y0 = nx - 14, 22
                    ax.plot([x1 - 100 / px_z, x1], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
                    ax.plot([x1, x1], [y0, y0 + 100 / px_e], color="white", lw=1.2, solid_capstyle="butt")
                    ax.text(x1 - 50 / px_z, y0 - 3, "100 µm", color="white", fontsize=5.8, ha="center", va="top")
                    ax.text(x1 - 4, y0 + 50 / px_e + 2, "100 MeV", color="white", fontsize=5.8, ha="right", va="center")
        for q, lab in enumerate(("Measured", "Surrogate", "Bmad")):
            fig.text(fx(left - 0.1), fy(y - (q + 0.5) * ih - q * gy), lab, fontsize=8.5, ha="right", va="center",
                     fontweight="bold" if q == 0 else "normal", color=BLUE if q == 1 else INK)
        y -= 3 * ih + 2 * gy + bgap
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    info, C = render(a.probe, a.steps, set(a.runs))
    np.savez_compressed(OUT / f"gallery_{a.probe}.npz", **C)
    (OUT / f"gallery_{a.probe}.json").write_text(json.dumps(info, indent=1))
    for s in info["slots"]:
        figure(info, C, s, OUT / (f"gallery_{a.probe}" + (f"_sign{s + 1}" if len(info["slots"]) > 1 else "") + ".png"))


if __name__ == "__main__":
    main()
