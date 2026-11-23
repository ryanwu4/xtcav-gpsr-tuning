"""Figures for the charge-share finding (log 11-23 10:30): a scan gallery of a Bmad probe with Bmad's beams as tracked
and re-weighted to the charge share of the fit's own beam, and the image distance against the drive charge share.

Gallery: per run a few fitted steps; measured image, surrogate, Bmad as tracked, Bmad at the fit's share (same beams,
the two bunches' charges scaled; stageG_ff_stretch_check.xtcavf_beam). One figure per TCAV sign.
Curve: median image distance of Bmad against the measured images over the re-weighting runs of
scripts/stageG_e300_share_runs.sh (results/stageG/ff_stretch/<probe>_share*.json) and the as-tracked scores.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 \\
    PYTHONPATH=$PWD/src python scripts/stageG_share_gallery.py s2e_efb_probe_E300_e331conv [--steps 4] [--curve PROBE ...]
-> results/stageG/figures/share_gallery_<probe>_sign<k>.png, share_curve_<probe>.png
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
import stageF_score_bmad_probe as S  # noqa: E402
from stageG_ff_stretch_check import xtcavf_beam  # noqa: E402
from stageG_probe_gallery import BLUE, INK, MUTED, show  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "figures"
FF = REPO / "results" / "stageG" / "ff_stretch"
ROWS = (("real", "Measured"), ("cnf", "Surrogate"), ("bmad", "Bmad as tracked"), ("bmad_fit", "Bmad, charges\nas the fit has them"))


@torch.no_grad()
def render(name, steps):
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda" if torch.cuda.is_available() else "cpu")
    by = {}
    for r in probe["rows"]:
        if r["point"] == "fit":
            by.setdefault(r["run"], []).append(r)
    slots = [s for s in range(t["images"].shape[0]) if float(t["images"][s].sum()) > 0]
    recs, ims = [], {k: [] for k, _ in ROWS}
    for run, rows in by.items():
        rows = sorted(rows, key=lambda r: r["scan_deg"])
        for r in [rows[int(round(i))] for i in np.linspace(0, len(rows) - 1, min(steps, len(rows)))]:
            i = pos[(r["run"], r["step"])]
            h5 = pdir / f"sample_{r['idx']:05d}_XTCAVF.h5"
            cnf = m.forward_full(rows=[i])[0]
            _, qd, qw = m._beam(m.knobs()[[i]], [i])
            share = float(qd.sum() / (qd.sum() + qw.sum()))
            beam, bd, bw = xtcavf_beam(m, h5)
            tracked = float(bd.sum() / (bd.sum() + bw.sum()))
            bmad = S.render(m, beam, bd, bw, i)[0]
            bfit = S.render(m, *xtcavf_beam(m, h5, share), i)[0]
            for s in slots:
                if float(t["images"][s, i].sum()) <= 0:
                    continue
                im = {"real": t["images"][s, i], "cnf": cnf[s, 0], "bmad": bmad[s, 0], "bmad_fit": bfit[s, 0]}
                im = {k: v.float().cpu().numpy() for k, v in im.items()}
                for k in ims:
                    ims[k].append(im[k])
                recs.append({"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"]), "slot": int(s), "share_fit": share,
                             "share_tracked": tracked, **{f"tv_{k}": float(np.abs(im[k] - im["real"]).sum()) for k in ("cnf", "bmad", "bmad_fit")}})
    info = {"probe": name, "fit": str(pt["fit"]), "session": m.session, "slots": slots, "rows": recs}
    return info, {k: np.stack(v).astype(np.float32) for k, v in ims.items()}


def figure(info, C, slot, path):
    recs = [(k, r) for k, r in enumerate(info["rows"]) if r["slot"] == slot]
    runs = list(dict.fromkeys(r["run"] for _, r in recs))
    ncol = max(sum(r["run"] == run for _, r in recs) for run in runs)
    ny, nx = C["real"].shape[1:]
    iw = 2.1
    ih = iw * ny / nx
    nq = len(ROWS)
    gx, gy, left, top, head, bgap = 0.06, 0.05, 1.55, 1.15, 0.42, 0.26
    W = left + ncol * iw + (ncol - 1) * gx + 0.25
    H = top + len(runs) * (head + nq * ih + (nq - 1) * gy) + (len(runs) - 1) * bgap + 0.2
    fig = plt.figure(figsize=(W, H))
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    sf, st = np.median([r["share_fit"] for _, r in recs]), np.median([r["share_tracked"] for _, r in recs])
    sign = f", TCAV sign {slot + 1} of {len(info['slots'])}" if len(info["slots"]) > 1 else ""
    fig.text(fx(0.3), fy(H - 0.3), f"{info['session']}: {Path(info['fit']).stem}{sign}", fontsize=12, fontweight="bold", va="center")
    fig.text(fx(0.3), fy(H - 0.52),
             f"Bmad at the fitted state has a drive charge share of {st:.3f}; the fit's model renders {sf:.3f} from the same inputs. Bottom row: the same Bmad beams\n"
             "with the two bunches' charges scaled to the fit's share, nothing else changed. Time is horizontal and energy vertical; colour scale set by the\n"
             "measured image of each column. TV = image error against the measured image (0 = identical, 2 = no overlap).",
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
            for q, (src, _) in enumerate(ROWS):
                ax = fig.add_axes([fx(x), fy(y - (q + 1) * ih - q * gy), fx(iw), fy(ih)])
                show(ax, C[src][k], vmax)
                if src != "real":
                    ax.text(0.97, 0.06, f"TV {r['tv_' + src]:.2f}", color="white", fontsize=6.8, ha="right", va="bottom", transform=ax.transAxes, fontweight="bold")
        for q, (_, lab) in enumerate(ROWS):
            fig.text(fx(left - 0.1), fy(y - (q + 0.5) * ih - q * gy), lab, fontsize=8.3, ha="right", va="center",
                     fontweight="bold" if q in (0, 3) else "normal", color=BLUE if q == 1 else INK)
        y -= nq * ih + (nq - 1) * gy + bgap
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("->", path)


def curve(probes, labels, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for p, lab, col in zip(probes, labels, (BLUE, "#c2410c", "#15803d")):
        pts, tracked, surr, model = [], None, None, None
        for f in sorted(FF.glob(f"{p}_share*.json")) + [FF / f"{p}.json"]:
            d = json.loads(f.read_text())
            if d.get("ff_from") or d.get("beams"):
                continue
            if d.get("share") is None:
                rows = json.loads((REPO / "data" / p / "score.json").read_text())["rows"]
                tracked = (float(np.median([r["q_drive_nC"] / (r["q_drive_nC"] + r["q_witness_nC"]) for r in rows])), d["median"]["bmad_meas"])
                surr = d["median"]["surr_meas"]
            elif d["share"] == "model":
                model = (d["median"]["share"], d["median"]["bmad_meas"])
            else:
                pts.append((float(d["share"]), d["median"]["bmad_meas"]))
        pts = sorted(pts + ([tracked] if tracked else []))
        ax.plot(*zip(*pts), "-o", color=col, ms=4, lw=1.4, label=f"{lab}: Bmad, re-weighted")
        if tracked:
            ax.plot(*tracked, "o", color=col, ms=10, mfc="none", mew=1.6)
            ax.annotate("as tracked", tracked, textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=7.5, color=col)
        if model and surr is not None:
            ax.plot([model[0]], [surr], "s", color=col, ms=6, label=f"{lab}: surrogate at the fit's share")
    ax.set_xlabel("drive charge share")
    ax.set_ylabel("Bmad against measured, image error (median)", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--curve", nargs="*", default=None, help="probes of the share curve (default: the gallery's probe)")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--no-gallery", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_gallery:
        info, C = render(a.probe, a.steps)
        (OUT / f"share_gallery_{a.probe}.json").write_text(json.dumps(info, indent=1))
        for s in info["slots"]:
            figure(info, C, s, OUT / f"share_gallery_{a.probe}_sign{s + 1}.png")
    probes = a.curve or [a.probe]
    curve(probes, a.labels or probes, OUT / f"share_curve_{a.probe}.png")


if __name__ == "__main__":
    main()
