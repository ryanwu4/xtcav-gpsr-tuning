"""Start state for an identified-directions fit: a fit's state with its machine-input pulls projected onto a set of
identified directions (scripts/stageG_e331_jacobian.py), everything else (per-run shifts, scan gains, session offsets,
streak, energy scale, blur) as fitted (docs/stageG_log.md 11-19 14:29).

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    python scripts/stageG_efb_projected_start.py --fit results/stageE/fits/E331_H_long_limits.json \\
      --subspace results/stageG/identifiability/subspace_E331_H_long_limits_fitted_cut0.05.json \\
      --out results/stageE/fits/E331_H_long_limits_projected_fitted_start.json
Prints the image loss (forward only) of the fit as fitted, of the projected state and of the same nuisances with the
inputs at the prior centres.
--jitter SIGMA --seed S (11-20, restarts of the restricted fit): after the projection add a random step inside the
directions (N(0, SIGMA) prior sigma along each direction) and jitter the per-run L1 and L2 shifts by N(0, 0.5 deg).
-> a JSON with "state" (run_stageE_fit.py --init-state reads it), the pulls before and after, and the image losses
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from stageF_make_bmad_probe import fit_session  # noqa: E402
from stageG_e331_jacobian import set_ff_pull, set_pull  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--subspace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jitter", type=float, default=0.0, help="random step inside the directions, prior sigma per direction")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    F.configure_from_fit(d)
    cfg, _, models, tgts, _, _ = F.make_models([fit_session(REPO / a.fit)], "A", "win", "cuda")
    F.load_state(models, min(d["fits"], key=lambda q: q["final_img_loss"])["state"])
    m = models[0]
    names, p = F.input_pulls(m)
    p = p.detach().cpu().numpy()
    sub = json.loads((REPO / a.subspace).read_text())
    assert sub["names"] == names, "the directions' inputs differ from the fit's"
    V = np.array(sub["directions"], float)
    n_cnf = len(m.s.fit_knobs)

    def set_pulls(q):
        with torch.no_grad():
            for j in range(n_cnf):
                set_pull(m, j, q[j])
            for j in range(len(q) - n_cnf):
                set_ff_pull(m, j, q[n_cnf + j])
        got = F.input_pulls(m)[1].detach().cpu().numpy()
        assert np.abs(got - q).max() < 2e-3, np.abs(got - q).max()

    def img():
        with torch.no_grad():
            return float(F.evaluate(models, tgts, cfg)[0]["img"])

    out = {"source_fit": a.fit, "subspace": a.subspace, "img_fit": img()}
    set_pulls(np.zeros_like(p))
    out["img_inputs_at_centres"] = img()
    q = V @ (V.T @ p)
    set_pulls(q)
    out["img_projected"] = img()
    if a.jitter > 0:
        rng = np.random.default_rng(2000 + a.seed)
        q = q + V @ rng.normal(0.0, a.jitter, size=V.shape[1])
        lim = np.full(len(q), np.inf)                       # hard limit of each input [prior sigma]; start within 0.9 of it
        for j in range(n_cnf):
            lo = getattr(m.s, "bound_lo", None)
            b = m.s.bound_norm[j] if lo is None else (m.s.bound_hi[j] if q[j] >= 0 else lo[j])
            lim[j] = float(b) / float(m.s.sigma_norm[j])
        fb = getattr(m, "ff_bound", None)
        if fb is not None:
            lim[n_cnf:] = fb.detach().cpu().numpy()
        q = np.clip(q, -0.9 * lim, 0.9 * lim)
        set_pulls(q)
        with torch.no_grad():
            for prm in (m.l1_shift_deg, m.l2_shift_deg):
                prm.add_(torch.tensor(rng.normal(0.0, 0.5, size=tuple(prm.shape)), dtype=prm.dtype, device=prm.device))
        out.update(jitter=a.jitter, seed=a.seed, img_jittered=img())
    out.update(pulls_fit=dict(zip(names, p.tolist())), pulls_projected=dict(zip(names, q.tolist())), state=F.state(models))
    (REPO / a.out).write_text(json.dumps(out))
    print(f"{a.fit}: image loss {out['img_fit']:.4f}, |pulls| {np.linalg.norm(p):.2f} sigma")
    print(f"   inputs projected onto {V.shape[1]} directions: image loss {out['img_projected']:.4f}, |pulls| {np.linalg.norm(q):.2f}")
    print(f"   inputs at the prior centres: image loss {out['img_inputs_at_centres']:.4f}")
    if a.jitter > 0:
        print(f"   jittered start (seed {a.seed}, {a.jitter} sigma per direction): image loss {out['img_jittered']:.4f}, |pulls| {np.linalg.norm(q):.2f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
