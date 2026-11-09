"""Stage G identifiability study (Ryan 11-08): does the surrogate prefer the wrong state, or did the fit miss the
right one?

For a recovery fit (run_stageE_fit --e331-targets <truth dir>), the fit's own image loss (surrogate vs the
Bmad-made targets, the fitted window steps) at points on the straight line from the true state (t = 0) to the
fitted state (t = 1). The true state is put into the recovery fit's model: per-run settings, session offsets,
streak and blur from the truth's source fit, the machine inputs set from the true pulls (the box walls can differ
between surrogates). If loss(t=0) > loss(t=1) the surrogate itself prefers the fitted (wrong) state; if lower, the
optimizer missed a better minimum.

  PYTHONPATH=$PWD/src python scripts/stageG_truth_loss.py results/stageE/fits/E331_R_gb_full.json results/stageG/truth/gb \\
      [--t 0 0.25 0.5 0.75 1] [--device cpu]
-> <fit>.truthloss.json
With fit 'none': the surrogate's image loss at the true state only (no recovery fit needed), set up as the truth's
source fit with the known-answer targets -> <truth dir>/truthloss.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def best_state(path):
    d = json.loads((REPO / path).read_text())
    return min(d["fits"], key=lambda q: q["final_img_loss"])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("truth_dir")
    ap.add_argument("--t", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default=None, help="evaluate with this surrogate instead of the fit's (same input box)")
    a = ap.parse_args()
    tr = json.loads((REPO / a.truth_dir / "truth.json").read_text())
    only = a.fit == "none"
    if only:
        a.t, d = [0.0], json.loads((REPO / tr["fit"]).read_text())
        F.configure_from_fit(d)
        F.E331_TARGETS_DIR = a.truth_dir
    else:
        d = json.loads((REPO / a.fit).read_text())
        assert d["e331_targets"] == a.truth_dir, (d["e331_targets"], a.truth_dir)
        F.configure_from_fit(d)
    if a.model:
        F.MODEL = a.model
    cfg, _, models, tgts, metas, runs_of = F.make_models(["E331"], "A", "win", a.device)
    m = models[0]
    src = best_state(tr["fit"])
    fitted = None if only else best_state(a.fit)["state"]
    runs = [f"E331/{r['run']}" for r in runs_of[0]]
    keep = [i for i, k in enumerate(src["per_run"]) if k in runs]          # the truth's 13 runs -> the fit's 12
    assert [list(src["per_run"])[i] for i in keep] == runs, "run order differs"
    st0 = {k: ([v[i] for i in keep] if k in ("l2_shift_deg", "l1_shift_deg", "l2_gain_m1") else v)
           for k, v in src["state"][0].items()}
    F.load_state(models, [st0])                                             # true per-run settings, streak, blur
    names, _ = F.input_pulls(m)
    n_cnf = len(m.s.fit_knobs)
    p_true = np.array([tr["pulls"][k] for k in names])
    clipped = []
    for j in range(n_cnf):                                                  # true inputs in this model's box
        d_norm = p_true[j] * float(m.s.sigma_norm[j])
        b = float(m.s.bound_hi[j] if d_norm >= 0 else m.s.bound_lo[j])
        if abs(d_norm) > 0.999 * b:
            clipped.append(names[j])
            d_norm = float(np.sign(d_norm)) * 0.999 * b
        m.delta_raw[j] = float(np.arctanh(d_norm / b))
    if getattr(m, "mfff", False):
        m.ff_pull.copy_(torch.tensor(p_true[n_cnf:], dtype=m.ff_pull.dtype))
    true_state = F.state(models)
    _, p_chk = F.input_pulls(m)
    assert np.allclose(p_chk.cpu().numpy(), p_true, atol=1e-6) or clipped, "true pulls not reproduced"
    out = {"fit": a.fit, "truth": a.truth_dir, "model": F.MODEL, "fit_img_loss_reported": None if only else best_state(a.fit)["final_img_loss"],
           "clipped_inputs": clipped, "points": []}
    for t in a.t:
        st = copy.deepcopy(true_state)
        for k in st[0]:
            if fitted and k in fitted[0]:
                st[0][k] = (np.asarray(true_state[0][k]) * (1 - t) + np.asarray(fitted[0][k]) * t).tolist()
        F.load_state(models, st)
        t0 = time.time()
        ev = F.evaluate(models, tgts, cfg)[0]
        _, p = F.input_pulls(m)
        out["points"].append({"t": t, "img": ev["img"], "split": ev["split"],
                              "pull_rms": float(p.pow(2).mean().sqrt()),
                              "per_image_tv": np.asarray(ev["per_image_tv"]).tolist()})
        print(f"t={t:.2f}: image loss {ev['img']:.4f} (pull rms {out['points'][-1]['pull_rms']:.2f}; "
              f"{time.time() - t0:.0f} s)", flush=True)
    if only:
        (REPO / a.truth_dir / f"truthloss{'_' + a.model if a.model else ''}.json").write_text(json.dumps(out, indent=1))
        print(f"{a.truth_dir}: surrogate image loss at the true state {out['points'][0]['img']:.4f}"
              + (f"; clipped {clipped}" if clipped else ""))
        return
    (REPO / (a.fit[:-5] + f".truthloss{'_' + a.model if a.model else ''}.json")).write_text(json.dumps(out, indent=1))
    pt = {q["t"]: q["img"] for q in out["points"]}
    print(f"{Path(a.fit).stem}: " + ", ".join(f"t={t:g} {v:.4f}" for t, v in sorted(pt.items())) + " "
          f"(reported {out['fit_img_loss_reported']:.4f})" + (f"; clipped {clipped}" if clipped else ""))


if __name__ == "__main__":
    main()
