"""Stage E phase 0: seconds per fit iteration (forward + backward over all window rows) and peak
GPU memory of the joint E300 window fit, for particle count x chunk size settings.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_iter_timing.py \
      65536:3 32768:6 16384:12 16384:22
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as R  # noqa: E402
from xtcav_gpsr_tuning.fit import run_fit_chunked  # noqa: E402


def main():
    dev = "cuda"
    cfg0, setup, base, ridx, scan, tgt, meta = R.build(R.ORDER, "win", False, dev)
    for spec in sys.argv[1:]:
        n, chunk = (int(v) for v in spec.split(":"))
        m, cfg_d2 = R.make_model({**cfg0, "n_particles": n}, setup, base, ridx, scan, dev)
        torch.cuda.reset_peak_memory_stats()
        kw = dict(lam=float(cfg_d2["lambda_reach"]), lr=0.04, w_q=float(cfg0.get("w_charge_split", 0.1)),
                  mask=tgt["mask"], step_weights=tgt["weights"], targets_off=tgt["off"],
                  w_off=float(cfg0.get("w_off", 0.1)), prior="ridge", l2ref_sigma_deg=R.L2_SIGMA_DEG,
                  nu_y_sigma_ln=cfg0.get("nu_y_prior_sigma"), dtr_sigma_frac=cfg0.get("dtr_prior_sigma_frac"),
                  off_step_weights=tgt["off_weights"], l1ref_sigma_deg=R.L1_SIGMA_DEG,
                  lam_cal=float(cfg_d2["lambda_cal"]))
        run_fit_chunked(m, tgt["images"], tgt["splits"], iters=1, chunk=chunk, **kw)   # warm-up
        torch.cuda.synchronize(); t0 = time.perf_counter()
        run_fit_chunked(m, tgt["images"], tgt["splits"], iters=3, chunk=chunk, **kw)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 3
        print(f"N {n:6d} chunk {chunk:2d}: {dt:.1f} s per iteration, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
              flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
