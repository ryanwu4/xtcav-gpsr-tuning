"""Surrogate against Bmad at the beam level, per row of a probe: which part of the streaked time profile differs.

  z profile        histogram of the particles' longitudinal position at the TCAV (pure longitudinal)
  streaked profile histogram of the tracked screen x at one TCAV sign, in bunch um (screen x / calibration): what the image's
                   time axis shows = z plus the unstreaked x of each particle
  off profile      histogram of the unstreaked screen x (TCAV off), in the same units: the transverse part alone
Each as a total-variation distance between the surrogate's and Bmad's unit-sum histograms (same bins, same smoothing),
for both bunches together and for each bunch. Also the slope of unstreaked screen x against z (tilt) per bunch, in units
of the streak. Nothing is fitted.

  XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTHONPATH=$PWD/src \\
    python scripts/stageG_gap_beams.py PROBE [EVERY]
-> results/stageG/gap/beams_<probe>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "gap"
sys.path.insert(0, str(REPO / "scripts"))
import stageF_score_bmad_probe as S  # noqa: E402

BIN_UM, SMOOTH_BINS = 2.0, 1.5


def hist(v, w, lo, hi):
    h, _ = np.histogram(v, bins=int(round((hi - lo) / BIN_UM)), range=(lo, hi), weights=w)
    return gaussian_filter1d(h / w.sum(), SMOOTH_BINS)


def tvh(va, wa, vb, wb):
    lo = min(va.min(), vb.min()) - 10.0
    hi = max(va.max(), vb.max()) + 10.0
    return float(np.abs(hist(va, wa, lo, hi) - hist(vb, wb, lo, hi)).sum())


def slope(x, z, w):
    zm, xm = np.average(z, weights=w), np.average(x, weights=w)
    return float(np.average((z - zm) * (x - xm), weights=w) / np.average((z - zm) ** 2, weights=w))


def slice_stats(x, z, w, n=30):
    """x split by z into n equal-charge slices: rms of x inside the slices (the part that does not follow z) and rms of
    the slice means (the part that does)."""
    o = np.argsort(z)
    x, w = x[o], w[o]
    edges = np.searchsorted(np.cumsum(w) / w.sum(), np.linspace(0, 1, n + 1)[1:-1])
    parts = [(xa, wa) for xa, wa in zip(np.split(x, edges), np.split(w, edges)) if len(xa) > 1]
    mu = np.array([np.average(xa, weights=wa) for xa, wa in parts])
    var = np.array([np.average((xa - m_) ** 2, weights=wa) for (xa, wa), m_ in zip(parts, mu)])
    wt = np.array([wa.sum() for _, wa in parts])
    return float(np.sqrt(np.average(var, weights=wt))), float(np.sqrt(np.average((mu - np.average(mu, weights=wt)) ** 2, weights=wt)))


@torch.no_grad()
def coords(m, beam, qd, qw):
    """per particle: z [um], unstreaked screen x and streaked screen x (sign +) in bunch um, charge; drive count."""
    nd0, m.n = m.n, qd.shape[1]
    try:
        off = m._track(beam, 0.0, m.phi * 360.0)
        on = m._track(beam, 1.0, m.phi * 360.0)
        x0, x1 = off.x[0].cpu().numpy().copy(), on.x[0].cpu().numpy().copy()
    finally:
        m.n = nd0
    cal = float(S.sep_cal(m))
    z = beam.particles[0, :, 4].cpu().numpy() * 1e6
    q = torch.cat([qd, qw], dim=1)[0].cpu().numpy()
    s = np.sign(slope(x1 - x0, z, q))                                # the streak's sign on the screen
    return z, 1e6 * x0 / cal, s * 1e6 * (x1 - x0) / cal + 1e6 * x0 / cal * s, q, qd.shape[1], cal


@torch.no_grad()
def main():
    name = sys.argv[1]
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    pdir = REPO / "data" / name
    probe = json.loads((pdir / "probe.json").read_text())
    pt = probe["points"]["fit"]
    m, t, pos, _ = S.build(REPO / pt["fit"], pt["state"], "cuda")
    rows = [r for r in probe["rows"] if r["point"] == "fit"][::every]
    out = []
    for r in rows:
        i = pos[(r["run"], r["step"])]
        bs, qd, qw = m._beam(m.knobs()[[i]], [i])
        bb, qdb, qwb, _ = S.bmad_beam(m, pdir / f"sample_{r['idx']:05d}_XTCAVF.h5")
        zs, os_, ss, qs, ns, cal = coords(m, bs, qd, qw)
        zb, ob, sb, qb, nb, _ = coords(m, bb, qdb, qwb)
        rec = {"run": r["run"], "step": int(r["step"]), "scan_deg": float(r["scan_deg"]), "cal": cal}
        for lab, (a, b) in (("z", (zs, zb)), ("streaked", (ss, sb)), ("off", (os_, ob))):
            a0, b0 = a - np.average(a, weights=qs), b - np.average(b, weights=qb)        # each in its own charge-centroid frame
            rec[f"tv_{lab}"] = tvh(a0, qs, b0, qb)
            rec[f"tv_{lab}_drive"] = tvh(a0[:ns], qs[:ns], b0[:nb], qb[:nb])
            rec[f"tv_{lab}_witness"] = tvh(a0[ns:], qs[ns:], b0[nb:], qb[nb:])
        for lab, sl in (("drive", (slice(None, ns), slice(None, nb))), ("witness", (slice(ns, None), slice(nb, None)))):
            rec[f"tilt_s_{lab}"] = slope(os_[sl[0]], zs[sl[0]], qs[sl[0]])
            rec[f"tilt_b_{lab}"] = slope(ob[sl[1]], zb[sl[1]], qb[sl[1]])
            rec[f"off_rms_s_{lab}"] = float(np.sqrt(np.cov(os_[sl[0]], aweights=qs[sl[0]])))
            rec[f"off_rms_b_{lab}"] = float(np.sqrt(np.cov(ob[sl[1]], aweights=qb[sl[1]])))
            rec[f"sz_s_{lab}"] = float(np.sqrt(np.cov(zs[sl[0]], aweights=qs[sl[0]])))
            rec[f"sz_b_{lab}"] = float(np.sqrt(np.cov(zb[sl[1]], aweights=qb[sl[1]])))
            rec[f"slice_in_s_{lab}"], rec[f"slice_mean_s_{lab}"] = slice_stats(os_[sl[0]], zs[sl[0]], qs[sl[0]])
            rec[f"slice_in_b_{lab}"], rec[f"slice_mean_b_{lab}"] = slice_stats(ob[sl[1]], zb[sl[1]], qb[sl[1]])
            rec[f"off_mean_s_{lab}"] = float(np.average(os_[sl[0]], weights=qs[sl[0]]) - np.average(os_, weights=qs))
            rec[f"off_mean_b_{lab}"] = float(np.average(ob[sl[1]], weights=qb[sl[1]]) - np.average(ob, weights=qb))
        out.append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"beams_{name}.json").write_text(json.dumps(out))
    c = lambda k: np.array([o[k] for o in out], float)
    med = lambda k: float(np.median(c(k)))
    print(f"== {name}: {len(out)} rows; calibration {out[0]['cal']:.2f} screen um per bunch um; bins {BIN_UM} um, smoothing {SMOOTH_BINS} bins")
    for lab, what in (("z", "z profile (longitudinal only)"), ("streaked", "streaked profile (time axis of the image)"), ("off", "unstreaked profile (transverse only)")):
        print(f"   {what:42s} both bunches {med('tv_' + lab):.3f} | drive {med('tv_' + lab + '_drive'):.3f} | witness {med('tv_' + lab + '_witness'):.3f}")
    for b in ("drive", "witness"):
        print(f"   {b:8s} unstreaked x in bunch um: rms surrogate {med('off_rms_s_' + b):.1f}, Bmad {med('off_rms_b_' + b):.1f}; "
              f"bunch length surrogate {med('sz_s_' + b):.1f}, Bmad {med('sz_b_' + b):.1f}; "
              f"tilt (unstreaked x per z, streak units) surrogate {med('tilt_s_' + b):+.3f}, Bmad {med('tilt_b_' + b):+.3f}, |difference| {np.median(np.abs(c('tilt_s_' + b) - c('tilt_b_' + b))):.3f}; "
              f"unstreaked offset of the bunch surrogate {med('off_mean_s_' + b):+.1f}, Bmad {med('off_mean_b_' + b):+.1f}, |difference| {np.median(np.abs(c('off_mean_s_' + b) - c('off_mean_b_' + b))):.1f}")
        print(f"   {b:8s} unstreaked x in 30 z slices, bunch um: spread inside the slices surrogate {med('slice_in_s_' + b):.1f}, Bmad {med('slice_in_b_' + b):.1f}; "
              f"rms of the slice means (the part that follows z) surrogate {med('slice_mean_s_' + b):.1f}, Bmad {med('slice_mean_b_' + b):.1f}")


if __name__ == "__main__":
    main()
