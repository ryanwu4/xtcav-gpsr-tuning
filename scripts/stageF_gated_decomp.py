"""Read-only: the fit's energy-gated drive-witness separation (as score_full computes it, the sign with a target)
over the fitted-window steps, at the NOMINAL streak (veff_frac = 0), for the fitted state and for the state with the
knob pulls, per-run L2 / L1 shifts and scan gains reset (session L2 / L1 offsets kept); ratio to the measured
separation.  python scripts/stageF_gated_decomp.py <fit json>  (E331 single-session fit; settings from the JSON)"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
from xtcav_gpsr_tuning.fit import energy_gated_separation  # noqa: E402

fit_json = sys.argv[1]
d = json.loads(Path(fit_json).read_text())
best = min(d["fits"], key=lambda x: x["final_img_loss"])
F.configure_from_fit(d)
_, _, models, tgts, metas, runs_of = F.make_models(["E331"], "A", "win", "cpu")
m, t, meta = models[0], tgts[0], metas[0]
rows = {(q["run"], q["step"]): q for q in d["score_full"]["rows"] if q["session"] == "E331"}
spec = {r["run"]: r for r in runs_of[0]}
keyed = [(q["run"], q["step"]) for q in meta]
fit = np.array([s in spec[r]["window"] for r, s in keyed])
meas = np.array([rows[k]["sep_meas_um"] for k in keyed])
ok = fit & (meas > 0)
runs = np.array([r for r, _ in keyed])
idx = np.flatnonzero(ok)
has = (t["images"].sum(dim=(-2, -1)) > 0).double()           # (2, rows) signs with a target


@torch.no_grad()
def gated(edit, veff_zero=True):
    F.load_state(models, best["state"])
    edit(m)
    if veff_zero:
        m.veff_frac.data.zero_()
    sm = float(np.hypot(2.0, float(m.blur_sigma_px()[0, 0])))
    out = []
    for lo in range(0, len(idx), 8):
        r = idx[lo:lo + 8].tolist()
        knobs = m.knobs()[r]
        beam, qd, qw = m._beam(knobs, r)
        q = torch.cat([qd, qw], dim=1)
        sep = torch.stack([energy_gated_separation(o.x, o.y * torch.exp(m.log_nu_y), q, m.n, sm, m.s.grid.pixel_m,
                                                   F.E331_CAL_SCALED)[0]
                           for o in (m._track(beam, sign, m.phi * 360.0) for sign in (1.0, -1.0))])
        h = has[:, r]
        out.append(((sep * h).sum(0) / h.sum(0).clamp_min(1.0)).numpy())
    s = np.concatenate(out)
    rr = s / meas[idx]
    per_run = [np.median(rr[runs[idx] == u]) for u in dict.fromkeys(runs[idx])]
    return np.median(rr), np.median(per_run), np.min(per_run), np.max(per_run), dict(zip(dict.fromkeys(runs[idx]), per_run))


def reset(m):
    for p in (m.delta_raw, m.l2_gain_m1, m.l2_shift_deg, m.l1_shift_deg):
        p.data.zero_()


cases = [("fitted state, fitted streak (check: ~1.02)", lambda m: None, False),
         ("fitted state, nominal streak", lambda m: None, True),
         ("pulls + gain + per-run shifts reset, nominal", reset, True)]
print(f"{len(idx)} fitted-window steps; energy-gated separation / measured")
res = {}
for lab, f, vz in cases:
    a, b, lo, hi, pr = gated(f, vz)
    res[lab] = pr
    print(f"  {lab:46s} all {a:5.2f}  runs med {b:5.2f}  [{lo:4.2f}, {hi:4.2f}]", flush=True)
print("per run:", "  ".join(f"{u} " + "/".join(f"{res[c][u]:.2f}" for c in res) for u in res[cases[0][0]]))
