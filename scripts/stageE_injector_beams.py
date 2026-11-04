"""Stage E: E331 injector beams for the S2E window sims (Impact-T, cathode -> L0AFEND).

Golden 2024-10-14 settings except the cathode charge (2150 pC: the E331 injector toroids
TORO_IN10_431/591/791 read 1.31x E300, whose 1.02e10 e is the golden 1.6 nC; logbook "2.1 nC")
and the drive-witness laser separation (distgen d2 avg_t = the logged separation: PSDL 126.2 ps
-> 8.8 ps, 127.2 -> 7.9, 125.2 -> 10.3). Pilot-campaign fidelity (1e5 particles, grid 64) and
the campaign's pinned L0AF reference, via twobunch-s2e-rl sim/injector.py. One process per beam.

  OMP_NUM_THREADS=1 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageE_injector_beams.py
-> results/stageE/injector/sep{7.9,8.8,10.3}ps/beam_L0AFEND.h5 (+ injector_info.json)
--drive-fraction F [--seps 8.8 10.3]: drive / witness laser split F (golden 0.75) -> sep<X>ps_df<F>/
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageE" / "injector"
REF = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/injector_cov_2026-10-16/l0af_reference.json")
CHARGE_PC = 2150.0
SEPARATIONS_PS = (7.9, 8.8, 10.3)


def one(job):
    sep, df = job
    from twobunch_s2e_rl.sim import injector as inj
    t0 = time.time()
    settings = {"distgen:total_charge:value": CHARGE_PC, "distgen:t_dist:dists:d2:avg_t:value": sep}
    if df is not None:
        settings["drive_fraction"] = df
    P, info = inj.injector_beam(settings, OUT / (f"sep{sep:g}ps" + (f"_df{df:g}" if df is not None else "")), 100_000, grid=64,
                                l0af_reference=json.loads(REF.read_text()))
    return sep, len(P), float(P.charge), time.time() - t0, info.get("counts", info.get("n_drive"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-fraction", type=float, default=None)
    ap.add_argument("--seps", type=float, nargs="+", default=SEPARATIONS_PS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.drive_fraction) for s in args.seps]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        for sep, n, q, dt, counts in pool.imap_unordered(one, jobs):
            print(f"separation {sep} ps: {n} particles, {q * 1e9:.4f} nC, {dt / 60:.1f} min, counts {counts}",
                  flush=True)


if __name__ == "__main__":
    sys.exit(main())
