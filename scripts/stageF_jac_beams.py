"""Stage F Phase 0.7: injector beams for the one-at-a-time S2E sensitivity study around the E331 TCAV0-matched point
(delay 8.16 ps, sigma_t W 1.86 / D 2.24 ps, 2150 pC, drive_fraction 0.72, golden solenoid / gun phase).

  OMP_NUM_THREADS=1 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_jac_beams.py
-> results/stageF/injector_grid/E331_jac_<label>/beam_L0AFEND.h5 (+ grid_point.json)
"""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageF_injector_grid import OUT, REF, SOL_GOLDEN, widths_and_sep  # noqa: E402

BASE = {"distgen:total_charge:value": 2150.0, "distgen:t_dist:dists:d2:avg_t:value": 8.16,
        "distgen:t_dist:dists:d1:sigma_t:value": 1.86, "distgen:t_dist:dists:d2:sigma_t:value": 2.24,
        "drive_fraction": 0.72, "SOL10111:solenoid_field_scale": SOL_GOLDEN}
VARIANTS = {
    "q1935": {"distgen:total_charge:value": 1935.0},
    "q2365": {"distgen:total_charge:value": 2365.0},
    "df0.66": {"drive_fraction": 0.66},
    "df0.78": {"drive_fraction": 0.78},
    "goldpulse": {"distgen:t_dist:dists:d1:sigma_t:value": 1.17, "distgen:t_dist:dists:d2:sigma_t:value": 1.17},
}


def one(label):
    from twobunch_s2e_rl.sim import injector as inj
    t0 = time.time()
    wd = OUT / f"E331_jac_{label}"
    P, _ = inj.injector_beam({**BASE, **VARIANTS[label]}, wd, 50_000, grid=64, l0af_reference=json.loads(REF.read_text()))
    res = {"label": label, "settings": {**BASE, **VARIANTS[label]}, "minutes": (time.time() - t0) / 60, **widths_and_sep(P)}
    (wd / "grid_point.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(len(VARIANTS)) as pool:
        for r in pool.imap_unordered(one, list(VARIANTS)):
            print(f"{r['label']}: sep {r['sep_p2p_ps']:.2f} ps, W {r['fit_W_um']:.0f} D {r['fit_D_um']:.0f} um, "
                  f"Q W {r['Q_W_pC']:.0f} D {r['Q_D_pC']:.0f} pC ({r['minutes']:.1f} min)", flush=True)
