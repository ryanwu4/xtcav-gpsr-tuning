"""What the image distance between the surrogate and Bmad is made of. Every row of a probe is rendered as the gallery
does (stageG_probe_gallery.render: measured, surrogate, Bmad), then per image: the whole distance, the distance of the
two projections (energy, time), after the best rigid shift, after a common blur; and how far each image is from itself
shifted by one pixel (sharpness: the same displacement costs more distance in a sharper image). Nothing is fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_images.py PROBE [PROBE ...] [--reuse]
-> results/stageG/gap/images_<probe>.npz / .json (the images), decomp_<probe>.json; --reuse skips the rendering
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "gap"
sys.path.insert(0, str(REPO / "scripts"))


def tv(a, b):
    return float(np.abs(a - b).sum())


def shift(a, dy, dx):
    return np.roll(np.roll(a, dy, 0), dx, 1)


def best_shift(a, b, ry=10, rx=24):
    """Shift of a (energy rows, time columns) that brings it closest to b."""
    best = (tv(a, b), 0, 0)
    for dy in range(-ry, ry + 1):
        ay = np.roll(a, dy, 0)
        for dx in range(-rx, rx + 1):
            d = tv(np.roll(ay, dx, 1), b)
            if d < best[0]:
                best = (d, dy, dx)
    return best


def decomp(a, b):
    d, dy, dx = best_shift(a, b)
    return dict(tv=tv(a, b), tv_E=tv(a.sum(1), b.sum(1)), tv_t=tv(a.sum(0), b.sum(0)), tv_shift=d, dy=dy, dx=dx,
                tv_blur2=tv(gaussian_filter(a, 2), gaussian_filter(b, 2)), tv_blur4=tv(gaussian_filter(a, 4), gaussian_filter(b, 4)),
                tv_blur8=tv(gaussian_filter(a, 8), gaussian_filter(b, 8)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reuse = "--reuse" in sys.argv
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        if not reuse:
            import stageG_probe_gallery as G
            info, C = G.render(name, 10000, set())
            np.savez_compressed(OUT / f"images_{name}.npz", **C)
            (OUT / f"images_{name}.json").write_text(json.dumps(info, indent=1))
        z = np.load(OUT / f"images_{name}.npz")
        info = json.loads((OUT / f"images_{name}.json").read_text())
        R, S, B = z["real"], z["cnf"], z["bmad"]
        rows = info["rows"]
        out = []
        for i in range(len(rows)):
            r, s, b = (x[i] / x[i].sum() for x in (R, S, B))
            rec = dict(run=rows[i]["run"], step=rows[i]["step"], scan=rows[i]["scan_deg"], slot=rows[i]["slot"])
            for lab, (p, q) in (("SB", (s, b)), ("BR", (b, r)), ("SR", (s, r))):
                rec.update({f"{lab}_{k}": v for k, v in decomp(p, q).items()})
            for lab, im in (("B", b), ("S", s), ("R", r)):
                rec[f"{lab}_sens_t"] = tv(im, shift(im, 0, 1))
                rec[f"{lab}_sens_E"] = tv(im, shift(im, 1, 0))
                rec[f"{lab}_npix"] = float(1.0 / (im ** 2).sum())
                rec[f"{lab}_peak"] = float(im.max())
            out.append(rec)
        (OUT / f"decomp_{name}.json").write_text(json.dumps({"pixel_m": info["pixel_m"], "cal": info["cal"], "rows": out}))
        c = lambda k: np.array([o[k] for o in out], float)
        med = lambda k: np.median(c(k))
        print(f"== {name}: {len(out)} images; pixel {info['pixel_m'] * 1e6:.2f} um, cal {info['cal']:.4g}")
        for lab, what in (("SB", "surrogate against Bmad"), ("BR", "Bmad against measured"), ("SR", "surrogate against measured")):
            print(f"   {what:27s} whole {med(lab + '_tv'):.3f} | energy projection {med(lab + '_tv_E'):.3f} | time projection {med(lab + '_tv_t'):.3f} | "
                  f"after best shift {med(lab + '_tv_shift'):.3f} (|dE| {np.median(np.abs(c(lab + '_dy'))):.0f} px, |dt| {np.median(np.abs(c(lab + '_dx'))):.0f} px) | "
                  f"blur 2 px {med(lab + '_tv_blur2'):.3f}, 4 px {med(lab + '_tv_blur4'):.3f}, 8 px {med(lab + '_tv_blur8'):.3f}")
        for lab, what in (("B", "Bmad"), ("S", "surrogate"), ("R", "measured")):
            print(f"   {what:10s} distance to itself shifted one pixel: time {med(lab + '_sens_t'):.3f}, energy {med(lab + '_sens_E'):.3f}; effective pixels {med(lab + '_npix'):.0f}; peak {med(lab + '_peak') * 1e3:.2f}e-3")


if __name__ == "__main__":
    main()
