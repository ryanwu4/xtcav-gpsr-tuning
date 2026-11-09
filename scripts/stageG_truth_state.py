"""Stage G identifiability study (Ryan 11-08): a random known-answer E331 state for the recovery test.

Every fitted machine input (34 surrogate inputs, 7 FF segment settings) is drawn from its prior at 1 sigma (inputs
clipped to 90 % of the distance to their training-box wall); the per-run L2 / L1 shifts and scan gains, the session
offsets, streak, energy scale and blur are copied from the from-scratch MFFF model's streak-bounded E331 fit (Ryan's
choice). Written as a one-restart fit JSON, so stageF_make_bmad_probe.py can turn it into a Bmad probe:
  PYTHONPATH=$PWD/src python scripts/stageG_truth_state.py --out results/stageG/truth/truthB_state.json
  python scripts/stageF_make_bmad_probe.py --name s2e_probe_E331_truthB --point tB results/stageG/truth/truthB_state.json fitted --workers 60
"""
import argparse
import copy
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
    ap.add_argument("--fit", default="results/stageE/fits/E331_G_scratch_vb10.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--scale", type=float, default=1.0, help="prior sigmas")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    F.configure_from_fit(d)
    _, _, models, _, metas, runs_of = F.make_models(["E331"], "A", "win", "cpu")
    best = min(d["fits"], key=lambda q: q["final_img_loss"])
    F.load_state(models, best["state"])
    m = models[0]
    rng = np.random.default_rng(a.seed)
    names, _ = F.input_pulls(m)
    n_cnf = len(m.s.fit_knobs)
    draw = rng.normal(0.0, a.scale, size=len(names))
    for j in range(n_cnf):
        d_norm = draw[j] * float(m.s.sigma_norm[j])
        b = float(m.s.bound_hi[j] if d_norm >= 0 else m.s.bound_lo[j])
        d_norm = float(np.clip(d_norm, -0.9 * b, 0.9 * b))
        m.delta_raw[j] = float(np.arctanh(d_norm / b))
    m.ff_pull.copy_(torch.tensor(draw[n_cnf:], dtype=torch.float64))
    names, p = F.input_pulls(m)
    out = copy.deepcopy(d)
    fit = copy.deepcopy(best)
    fit.update(state=F.state(models), **F.summary(models, runs_of, metas), seed=-1,
               note=f"stageG_truth_state.py: inputs drawn at {a.scale:g} sigma (seed {a.seed}), the rest from {a.fit}")
    out.update(tag=Path(a.out).stem, fits=[fit], truth_draw={"seed": a.seed, "scale": a.scale, "source_fit": a.fit,
                                                             "pulls": dict(zip(names, map(float, p)))})
    # score_full stays (the source fit's): stageF_score_bmad_probe.build reads its (run, step) rows
    dst = REPO / a.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    big = sorted(zip(names, map(float, p)), key=lambda kv: -abs(kv[1]))[:8]
    print(f"-> {dst}: pull rms {float(p.pow(2).mean().sqrt()):.2f}; largest " + ", ".join(f"{k} {v:+.2f}" for k, v in big))


if __name__ == "__main__":
    main()
