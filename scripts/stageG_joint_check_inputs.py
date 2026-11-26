"""Check of a joint fit's set-up with common machine inputs (run_stageE_fit.py --variant A): which fitted inputs are
common to the sessions and which are per session, and whether every common input has the same prior centre, prior
width and limits in every session's model. The session models share a common input's raw value and each maps it
through its own centre and limits, so a common input is one physical value for both days only if these agree.

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES="" \\
    python scripts/stageG_joint_check_inputs.py results/stageE/fits/smoke_JOINT.json [--expect-common 12]
Prints the table; exit 1 if a common input differs between the sessions or the number of common inputs is not the
expected one. Nothing is fitted (the fit file's settings are enough; its code-path check will do).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def describe(m):
    """{input: (centre low, centre high, width, limit low, limit high)} in the input's own units, and the per-session flags."""
    s, norm = m.s, m.s.norm
    lo, hi = np.array(norm["knob_low"], float), np.array(norm["knob_high"], float)
    out = {}
    for j, (k, c) in enumerate(zip(s.fit_knobs, s.knob_index)):
        span = hi[c] - lo[c]
        u = m.base[:, c].cpu().numpy()
        u0, u1 = float(u.min()), float(u.max())
        out[k] = np.array([lo[c] + u0 * span, lo[c] + u1 * span, float(s.sigma_norm[j]) * span,
                           lo[c] + (u0 - float(s.bound_lo[j])) * span, lo[c] + (u1 + float(s.bound_hi[j])) * span, span])
    mask = getattr(m, "sess_mask", None)
    own = {k: bool(mask[j]) for j, k in enumerate(s.fit_knobs)} if mask is not None else {k: True for k in s.fit_knobs}
    return out, own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit_json")
    ap.add_argument("--expect-common", type=int, default=None)
    a = ap.parse_args()
    d = json.loads((REPO / a.fit_json).read_text())
    assert len(d["sessions"]) > 1, "a joint fit file is needed"
    F.configure_from_fit(d)
    F.N_PARTICLES = 2048
    _, _, models, _, _, _ = F.make_models(d["sessions"], "A", "win", "cpu")
    desc = [describe(m) for m in models]
    names = list(models[0].s.fit_knobs)
    assert all(list(m.s.fit_knobs) == names for m in models), "the sessions do not fit the same inputs"
    own0 = desc[0][1]
    assert all(q[1] == own0 for q in desc), "the per-session flags differ between the session models"
    common = [k for k in names if not own0[k]]
    bad = []
    print(f"{d['tag']}: {len(names)} fitted inputs, {len(common)} common to {' and '.join(d['sessions'])}, {len(names) - len(common)} per session")
    print(f"{'input':44s} {'':8s} " + " | ".join(f"{s + ': centre':>18s} {'width':>10s} {'limit low':>11s} {'limit high':>11s}" for s in d["sessions"]))
    for k in names:
        rows = [q[0][k] for q in desc]
        tol = 1e-9 * rows[0][5]
        same = all(np.all(np.abs(r[:5] - rows[0][:5]) <= tol) for r in rows[1:])
        flag = ""
        if not own0[k] and not same:
            bad.append(k)
            flag = "   DIFFERS"
        centre = lambda r: f"{r[0]:.5g}" if abs(r[1] - r[0]) <= tol else f"{r[0]:.4g}..{r[1]:.4g}"
        print(f"{k:44s} {'per day' if own0[k] else 'common':8s} " + " | ".join(f"{centre(r):>18s} {r[2]:10.4g} {r[3]:11.5g} {r[4]:11.5g}" for r in rows) + flag)
    print("common: " + ", ".join(common))
    ok = not bad and (a.expect_common is None or len(common) == a.expect_common)
    print("check passed: every common input has the same centre, width and limits in every session" if ok else
          f"check FAILED: common inputs that differ between the sessions: {bad or 'none'}; common inputs {len(common)}, expected {a.expect_common}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
