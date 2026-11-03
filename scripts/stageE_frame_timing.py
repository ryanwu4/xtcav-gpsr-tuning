"""Stage E: seconds per forward+backward row and peak GPU memory, screen-axis render vs beam_frame
at several frame paddings and chunk sizes. Specs: 'axis:CHUNK' or 'PADX:PADY:CHUNK'.

  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src \
      ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_frame_timing.py E331 4 axis:12 150:80:6 100:40:8
"""

import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402
from xtcav_gpsr_tuning import fit as F  # noqa: E402

_init = F.ForwardModel.__init__


def main():
    session, n = sys.argv[1], int(sys.argv[2])
    E.MODEL = "cnf_wide2"
    for spec in sys.argv[3:]:
        p = spec.split(":")
        E.BEAM_FRAME, E.CHUNK = p[0] != "axis", int(p[-1])
        pad = (int(p[0]), int(p[1])) if E.BEAM_FRAME else None
        F.ForwardModel.__init__ = (lambda self, *a, **kw: _init(self, *a, **{**kw, "frame_pad_px": pad})) if pad else _init
        _, _, models, tgts, _, _ = E.make_models([session], "A", "win", "cuda", seed=0)
        m, t = models[0], tgts[0]
        torch.cuda.synchronize(), torch.cuda.reset_peak_memory_stats()
        dt = []
        try:
            for k in range(n + 1):
                rows = list(range(k * E.CHUNK, (k + 1) * E.CHUNK))
                t0 = time.time()
                imgs, _, off = m.forward_full(rows=rows)
                ((imgs - t["images"][:, rows]).abs().sum() + (off - t["off"][rows]).abs().sum()).backward()
                torch.cuda.synchronize()
                if k:                                      # first chunk = warm-up
                    dt.append(time.time() - t0)
            print(f"{session} {spec}: {sum(dt) / len(dt) / E.CHUNK:.3f} s per row ({E.CHUNK}-row chunks, n {len(dt)}), "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        except torch.OutOfMemoryError:
            print(f"{session} {spec}: out of memory", flush=True)
        del models, tgts, m, t
        imgs = off = None
        gc.collect(), torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
