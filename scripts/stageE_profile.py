"""Stage E phase 0: where does one fit iteration's time go? Times each stage of one chunk of the
joint E300 window fit (J_win setup): flow sampling, tracking, KDE render, blur/anchor, backward.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_profile.py [N:chunk]
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as R  # noqa: E402
from xtcav_gpsr_tuning.fit import off_row_shifts, shift_rows  # noqa: E402


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if hasattr(self, "_last"):
            self.t[self._name] = self.t.get(self._name, 0.0) + now - self._last
        self._name, self._last = name, now


def main():
    dev = "cuda"
    n, chunk = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "65536:3").split(":"))
    cfg, setup, base, ridx, scan, tgt, meta = R.build(R.ORDER, "win", False, dev)
    m, cfg_d2 = R.make_model({**cfg, "n_particles": n}, setup, base, ridx, scan, dev)
    B = base.shape[0]
    print(f"rows {B}, particles per bunch {m.n}, chunk {chunk}, flow dtype "
          f"{next(m.s.flow.parameters()).dtype if hasattr(m.s.flow, 'parameters') else '?'}", flush=True)
    rows = list(range(chunk))
    for rep in range(3):                              # rep 0 = warm-up
        T = Timer()
        torch.cuda.reset_peak_memory_stats()
        T("knobs")
        knobs = m.knobs()[rows]
        T("flow sample")
        beam, qd, qw = m._beam(knobs, rows)
        raw = []
        for sign in (+1.0, -1.0, 0.0):
            T("track")
            m._tdc.voltage = sign * m.v_nominal * (1.0 + m.veff_frac)
            m._tdc.phase = torch.tensor(m.phi * 360.0 / 360.0, dtype=torch.float64, device=dev)
            out = m.s.segment.track(beam)
            T("kde render")
            raw.append(m._render(beam, qd, qw, sign, m.phi * 360.0) if False else
                       __import__("xtcav_gpsr_tuning.screen", fromlist=["render_two_bunch"]).render_two_bunch(
                           (out.x[:, :m.n], out.y[:, :m.n]), (out.x[:, m.n:], out.y[:, m.n:]), qd, qw, m.s.grid,
                           anchor="none", y_scale=torch.exp(m.log_nu_y)))
        T("row correct + blur + anchor")
        shifts = off_row_shifts(raw[2])
        raw = [shift_rows(r, shifts) for r in raw]
        outs = [m._anchor(m._blur(r, s)) for r, s in zip(raw, (1.0, -1.0, 0.0))]
        T("loss")
        l = sum((o - tgt["images"][j, rows]).abs().sum() for j, o in enumerate(outs[:2]))
        l = l + (outs[2] - tgt["off"][rows]).abs().sum()
        T("backward")
        l.backward()
        T("end")
        if rep:
            tot = sum(T.t.values())
            print(f"rep {rep}: chunk total {tot:.2f} s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB; "
                  + ", ".join(f"{k} {v:.3f}" for k, v in T.t.items()), flush=True)
        m.zero_grad(set_to_none=True)


if __name__ == "__main__":
    main()
