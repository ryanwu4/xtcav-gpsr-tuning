"""Stage F Phase 0.4 (reduced): Impact-T gun-phase scan at the E331 settings, golden vs TCAV0-matched laser pulses.

Question (proposal F-A7): the measured bunches are 1.24-1.33x longer than the model's; Phase 0.3 attributes this to
longer laser pulses (W 1.86 / D 2.24 ps) at the golden gun phase, but a lower launch phase (operators: witness at
+20 deg from its Schottky extinction; model ~29 deg after zero field) could supply part of it. This scans
GUNF:theta0_deg around golden (-60.7) and records per-bunch fit widths, separation, transmitted charge and per-bunch
energies at L0AFEND (D-W energy -> the DL10 balance, measured +0.06..+0.3 MeV, model +0.75..+0.9).

L0AF stays at the pinned golden reference (no re-phasing after a gun phase change; an assumption).

  OMP_NUM_THREADS=1 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_gun_phase_scan.py --workers 16
-> results/stageF/gun_phase/<label>/, results/stageF/gun_phase/summary.json
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageF_injector_grid import REF, SOL_GOLDEN, widths_and_sep  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageF" / "gun_phase"
GOLDEN_THETA0 = 29.3 - 90.0
OFFSETS = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0)
PULSES = {"golden": (1.17, 1.17), "matched": (1.86, 2.24)}   # sigma_t W, D [ps]


def one(job):
    label, off, sw, sd = job
    from twobunch_s2e_rl.sim import injector as inj
    settings = {"distgen:total_charge:value": 2150.0, "distgen:t_dist:dists:d2:avg_t:value": 8.16,
                "distgen:t_dist:dists:d1:sigma_t:value": sw, "distgen:t_dist:dists:d2:sigma_t:value": sd,
                "drive_fraction": 0.72, "SOL10111:solenoid_field_scale": SOL_GOLDEN,
                "GUNF:theta0_deg": GOLDEN_THETA0 + off}
    t0 = time.time()
    wd = OUT / label
    try:
        P, info = inj.injector_beam(settings, wd, 50_000, grid=64, l0af_reference=json.loads(REF.read_text()))
        res = {"label": label, "gun_offset_deg": off, "sigma_t_W_ps": sw, "sigma_t_D_ps": sd,
               "n_l0afend": info["n_l0afend"], "minutes": (time.time() - t0) / 60, **widths_and_sep(P)}
    except Exception as e:                                   # keep the scan going
        res = {"label": label, "gun_offset_deg": off, "error": repr(e)}
    (wd / "scan_point.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f"{p}_off{o:+g}", o, *PULSES[p]) for p in PULSES for o in OFFSETS]
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(one, jobs):
            rows.append(r)
            msg = r.get("error") or (f"n {r['n_l0afend']}, sep {r['sep_p2p_ps']:.2f} ps, W {r['fit_W_um']:.0f} D "
                                     f"{r['fit_D_um']:.0f} um, E W {r['E_W_MeV']:.3f} D {r['E_D_MeV']:.3f} MeV "
                                     f"({r['minutes']:.1f} min)")
            print(f"{r['label']}: {msg}", flush=True)
            (OUT / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
