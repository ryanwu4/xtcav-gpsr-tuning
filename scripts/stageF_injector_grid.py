"""Stage F Phase 0.3: Impact-T injector grid (delay x witness / drive laser pulse length) vs the elog TCAV0 numbers.

The elog TCAV0 (PR10711, bunch frame, each day's calibration) gives per-bunch asymmetric-Gaussian fit widths
and the two-peak separation; the calibration-free ratios separation / sigma_z are the primary targets:
  E331 (5/1, PSDL 126.2): sep 2002 um (+90), W 533, D 873 um  -> sep/W 3.76, sep/D 2.29
  E300 era (PSDL 123):    sep 7.9-9.7 ps, 4/15 W 455, D 786 um -> sep/W 5.1-6.3, sep/D 3.14-3.51
Model today (sigma_t 1.17 ps both, drive_fraction 0.75): E331 8.8 ps 5.12 / 3.36; golden 9 ps 5.51 / 3.72.

Each grid point is one Impact-T run (twobunch-s2e-rl sim/injector.py, campaign fidelity 5e4 / grid 64,
drive_fraction 0.72 = the measured gun split); the beam is kept for later S2E checks. Measured at L0AFEND
(L0B + the LH chicane to PR10711 change the separation by ~1 % and the lengths by <~5 %, review 1 A1).

  OMP_NUM_THREADS=1 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_injector_grid.py --workers 45
-> results/stageF/injector_grid/<label>/beam_L0AFEND.h5, results/stageF/injector_grid/summary.json
"""

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageF" / "injector_grid"
REF = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/injector_cov_2026-10-16/l0af_reference.json")
C = 299792458.0
SOL_GOLDEN = -0.24375            # Impact-T solenoid scale for SOL121 = 0.390 (golden); E300 ran 0.395

GRIDS = {
    "E331": dict(charge=2150.0, sol=SOL_GOLDEN, delay=(7.6, 8.2, 8.8), sw=(1.17, 1.40, 1.63), sd=(1.17, 1.45, 1.75)),
    "E300": dict(charge=1600.0, sol=SOL_GOLDEN * 0.395 / 0.390, delay=(9.0, 10.0, 11.0), sw=(1.17, 1.32),
                 sd=(1.17, 1.45, 1.75)),
}


GRIDS_EXT = {   # second pass, around the first-pass best matches (longer pulses than golden)
    "E331": dict(charge=2150.0, sol=SOL_GOLDEN, delay=(7.9, 8.2, 8.5), sw=(1.7, 1.85, 2.0), sd=(1.95, 2.15, 2.35)),
    "E300": dict(charge=1600.0, sol=SOL_GOLDEN * 0.395 / 0.390, delay=(10.0, 11.0, 12.0), sw=(1.3, 1.45, 1.6),
                 sd=(1.75, 1.95, 2.15)),
}


def widths_and_sep(P):
    """Per-bunch asymmetric-Gaussian fit widths (10 um bins, 2-bin smoothing, as the elog GUI fits) and the
    two-peak separation of the combined profile (0.3 ps smoothing), in bunch-frame um; centroid separation."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks
    drive = P.weight == P.weight.max()
    out = {}
    for nm, m in (("W", ~drive), ("D", drive)):
        z = P.t[m] * C * 1e6
        z = z - z.mean()
        e = np.arange(z.min() - 50, z.max() + 50, 10.0)
        h, _ = np.histogram(z, e)
        h = gaussian_filter1d(h.astype(float), 2)
        x = 0.5 * (e[1:] + e[:-1])

        def ag(x, A, mu, sl, sr):
            return A * np.where(x < mu, np.exp(-0.5 * ((x - mu) / sl) ** 2), np.exp(-0.5 * ((x - mu) / sr) ** 2))
        try:
            po, _ = curve_fit(ag, x, h, p0=[h.max(), x[np.argmax(h)], z.std(), z.std()], maxfev=20000)
            out[f"fit_{nm}_um"] = float(0.5 * (abs(po[2]) + abs(po[3])))
        except RuntimeError:
            out[f"fit_{nm}_um"] = float("nan")
        out[f"rms_{nm}_um"] = float(z.std())
        out[f"Q_{nm}_pC"] = float(P.weight[m].sum() * 1e12)
        out[f"E_{nm}_MeV"] = float(np.mean(P.energy[m]) / 1e6)
    t = P.t * 1e12
    edges = np.arange(t.min() - 3, t.max() + 3, 0.02)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    tot = gaussian_filter1d(np.histogram(t, edges, weights=P.weight)[0], 0.3 / 0.02)
    pk, _ = find_peaks(tot, prominence=tot.max() * 0.05)
    pk = pk[np.argsort(tot[pk])[-2:]]
    out["sep_p2p_ps"] = float(abs(ctr[pk[1]] - ctr[pk[0]])) if len(pk) == 2 else float("nan")
    out["sep_centroid_ps"] = float((P.t[drive].mean() - P.t[~drive].mean()) * 1e12)
    sep_um = out["sep_p2p_ps"] * C * 1e-6
    out["sep_over_W"] = sep_um / out["fit_W_um"]
    out["sep_over_D"] = sep_um / out["fit_D_um"]
    return out


def one(job):
    label, session, delay, sw, sd = job
    from twobunch_s2e_rl.sim import injector as inj
    g = GRIDS[session]
    settings = {"distgen:total_charge:value": g["charge"], "distgen:t_dist:dists:d2:avg_t:value": delay,
                "distgen:t_dist:dists:d1:sigma_t:value": sw, "distgen:t_dist:dists:d2:sigma_t:value": sd,
                "drive_fraction": 0.72, "SOL10111:solenoid_field_scale": g["sol"]}
    t0 = time.time()
    wd = OUT / label
    try:
        P, info = inj.injector_beam(settings, wd, 50_000, grid=64, l0af_reference=json.loads(REF.read_text()))
        res = {"label": label, "session": session, "delay_ps": delay, "sigma_t_W_ps": sw, "sigma_t_D_ps": sd,
               "minutes": (time.time() - t0) / 60, **widths_and_sep(P)}
    except Exception as e:                                   # keep the grid going
        res = {"label": label, "session": session, "error": repr(e)}
    (wd / "grid_point.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=45)
    ap.add_argument("--sessions", nargs="+", default=list(GRIDS))
    ap.add_argument("--ext", action="store_true", help="the second-pass grid (GRIDS_EXT); summary_ext.json")
    args = ap.parse_args()
    if args.ext:
        GRIDS.update(GRIDS_EXT)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in args.sessions:
        g = GRIDS[s]
        for d, sw, sd in itertools.product(g["delay"], g["sw"], g["sd"]):
            jobs.append((f"{s}_d{d:g}_sw{sw:g}_sd{sd:g}", s, d, sw, sd))
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(one, jobs):
            rows.append(r)
            msg = r.get("error") or (f"sep p2p {r['sep_p2p_ps']:.2f} ps, W {r['fit_W_um']:.0f} D {r['fit_D_um']:.0f} um, "
                                     f"sep/W {r['sep_over_W']:.2f} sep/D {r['sep_over_D']:.2f} ({r['minutes']:.1f} min)")
            print(f"{r['label']}: {msg}", flush=True)
            (OUT / ("summary_ext.json" if args.ext else "summary.json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
