"""Table of the limits a fit puts on its machine inputs (docs/stageG_log.md 11-18 21:00): for each fitted surrogate
input and each FF setting the surrogate's training box, the session's centre (base row), the prior width, the reachable
range (tanh limits), what sets each side (the prior-sigma limit or the box), whether the range leaves the box, and the
fitted value.

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    python scripts/stageG_efb_input_limits.py results/stageE/fits/E331_H_long_under.json [--hard-sigma-inputs 2]
--hard-sigma-inputs N: show the limits the same fit would have with run_stageE_fit.py --hard-sigma-inputs E331 N
(the fitted values are then printed against those limits).
-> results/stageG/anchor/input_limits_<tag>[_inputsN].txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit_json")
    ap.add_argument("--hard-sigma-inputs", type=float, default=None)
    a = ap.parse_args()
    d = json.loads(Path(a.fit_json).read_text())
    F.configure_from_fit(d)
    fitted = min(d["fits"], key=lambda q: q["final_img_loss"]) if d.get("fits") else None
    ses = d.get("sessions", ["E331"])[0]                    # the session of a single-session fit
    pulls = fitted["pulls"][ses] if fitted else {}
    ffv = fitted.get("ff", {}).get(ses, {}) if fitted else {}
    if a.hard_sigma_inputs is not None:
        F.HARD_SIGMA_INPUTS[ses] = a.hard_sigma_inputs
    F.N_PARTICLES = 2048
    _, _, models, _, _, _ = F.make_models([ses], "A", "win", "cuda")
    m = models[0]
    s, norm = m.s, m.s.norm
    lo_box, hi_box = np.array(norm["knob_low"], float), np.array(norm["knob_high"], float)
    lines = [f"{d['tag']}: limits on the fitted machine inputs" + (f" with --hard-sigma-inputs {ses} {a.hard_sigma_inputs:g}" if a.hard_sigma_inputs is not None else " as fitted")
             + f" (hard_sigma {F.HARD_SIGMA}, hard_sigma_inputs {F.HARD_SIGMA_INPUTS})",
             "side set by: s = prior-sigma limit, b = the bound about the bundle baseline (box). 'OUT' = the reachable range leaves the training box.",
             f"{'input':46s} {'box low':>11s} {'box high':>11s} {'centre':>11s} {'sigma':>10s} {'limit low':>11s} {'limit high':>11s} set  n_sig lo/hi  {'fitted':>11s}  pull"]
    n_out = 0
    for j, (k, c) in enumerate(zip(s.fit_knobs, s.knob_index)):
        span = hi_box[c] - lo_box[c]
        u = m.base[:, c].cpu().numpy()
        u0, u1 = float(u.min()), float(u.max())
        sg, bl, bh = float(s.sigma_norm[j]), float(s.bound_lo[j]), float(s.bound_hi[j])
        phys = lambda x: lo_box[c] + x * span
        lim_lo, lim_hi = phys(u0 - bl), phys(u1 + bh)
        out = (u0 - bl < -1e-9) or (u1 + bh > 1 + 1e-9)
        n_out += out
        nl, nh = bl / sg, bh / sg
        hs = F.HARD_SIGMA_INPUTS.get(ses, F.HARD_SIGMA.get(ses) if k in F.EFB_SIGMA else None)
        sides = "".join("s" if hs is not None and abs(n - hs) < 1e-6 else "b" for n in (nl, nh))
        centre = f"{phys(u0):11.5g}" if u1 - u0 < 1e-9 else f"{phys(u0):.4g}..{phys(u1):.4g}"
        fit_txt = ""
        if k in pulls:
            v = phys(float(np.median(u))) + pulls[k] * sg * span
            fit_txt = f"{v:11.5g}  {pulls[k]:+.2f}" + ("  outside the new limit" if not (-nl - 1e-6 <= pulls[k] <= nh + 1e-6) else "")
        lines.append(f"{k:46s} {lo_box[c]:11.5g} {hi_box[c]:11.5g} {centre:>11s} {sg * span:10.4g} {lim_lo:11.5g} {lim_hi:11.5g}  {sides}  {nl:5.2f}/{nh:5.2f}  {fit_txt}"
                     + ("   OUT" if out else ""))
    if getattr(m, "mfff", False):
        b = getattr(m, "ff_bound", None)
        lines.append("FF settings (segment, no box): centre, sigma, limit [sigma], fitted, pull")
        for j, k in enumerate(m.ff_keys):
            bb = float(b[j]) if b is not None else float("inf")
            f = ffv.get(k, {})
            lines.append(f"{k:46s} {float(m.ff_base[j]):11.5g} {float(m.ff_sigma[j]):10.4g} {bb:6.2f}  "
                         + (f"{f['value']:11.5g}  {f['pull']:+.2f}" + ("  outside the new limit" if abs(f["pull"]) > bb + 1e-6 else "") if f else ""))
    lines.append(f"per-run / session: L1 session bound {getattr(m, 'session_bound', None)} sigma, scan-gain bound {getattr(m, 'l2_gain_bound', None)}; inputs whose range leaves the box: {n_out}")
    txt = "\n".join(lines)
    print(txt)
    suffix = f"_inputs{a.hard_sigma_inputs:g}" if a.hard_sigma_inputs is not None else ""
    (REPO / "results" / "stageG" / "anchor" / f"input_limits_{d['tag']}{suffix}.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
