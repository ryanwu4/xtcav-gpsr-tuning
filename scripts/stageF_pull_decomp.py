"""Read-only: surrogate centroid spacing / measured separation at a fitted E331 state (fitted-window steps), and with
parts of the state reset: all knob pulls zeroed, each large pull zeroed alone, the per-run L2 scan gain set to 1, and
the per-run L2 / L1 shifts zeroed (session offsets kept).  python scripts/stageF_pull_decomp.py <fit json>  (E331 single-session fit; settings from the JSON)"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

fit_json = sys.argv[1]
d = json.loads(Path(fit_json).read_text())
best = min(d["fits"], key=lambda x: x["final_img_loss"])
F.configure_from_fit(d)
_, _, models, _, metas, runs_of = F.make_models(["E331"], "A", "win", "cpu")
m, meta = models[0], metas[0]
rows = {(q["run"], q["step"]): q for q in d["score_full"]["rows"] if q["session"] == "E331"}
spec = {r["run"]: r for r in runs_of[0]}
keyed = [(q["run"], q["step"]) for q in meta]
fit = np.array([s in spec[r]["window"] for r, s in keyed])
meas = np.array([rows[k]["sep_meas_um"] for k in keyed])
ok = fit & (meas > 0)
runs = np.array([r for r, _ in keyed])
pulls = best["pulls"]["E331"]
names = list(m.s.fit_knobs)
big = sorted(pulls, key=lambda k: -abs(pulls[k]))[:6]


@torch.no_grad()
def ratio(edit):
    F.load_state(models, best["state"])
    edit(m)
    torch.manual_seed(1)
    g = torch.Generator().manual_seed(0)
    zd, zw = (torch.randn(4096, m.s.flow.latent_dim, generator=g) for _ in range(2))
    k = m.knobs().float()
    sp = torch.cat([m.s.flow.observables(k[b:b + 64], n=4096, z_drive=zd, z_witness=zw)["bunch_spacing"]
                    for b in range(0, len(k), 64)]).double().numpy()
    r = np.abs(1e6 * sp[ok]) / meas[ok]
    per_run = [np.median(r[runs[ok] == u]) for u in dict.fromkeys(runs[ok])]
    return np.median(r), np.median(per_run), np.min(per_run), np.max(per_run)


def zero_knobs(ks):
    def f(m):
        for kname in ks:
            m.delta_raw.data[names.index(kname)] = 0.0
    return f


cases = [("fitted state", lambda m: None), ("all knob pulls zeroed", lambda m: m.delta_raw.data.zero_())]
cases += [(f"zero {k} ({pulls[k]:+.2f})", zero_knobs([k])) for k in big]
cases += [("scan gain -> 1", lambda m: m.l2_gain_m1.data.zero_()),
          ("per-run L2 shifts zeroed", lambda m: m.l2_shift_deg.data.zero_()),
          ("per-run L1 shifts zeroed", lambda m: m.l1_shift_deg.data.zero_()),
          ("pulls + gain + per-run shifts reset", lambda m: [t.data.zero_() for t in (m.delta_raw, m.l2_gain_m1, m.l2_shift_deg, m.l1_shift_deg)])]
print(f"{ok.sum()} fitted-window steps with a measured separation; centroid |spacing| / measured")
print(f"  {'case':44s} {'all steps':>9s} {'runs med':>9s} {'min':>6s} {'max':>6s}")
for lab, f in cases:
    a, b, lo, hi = ratio(f)
    print(f"  {lab:44s} {a:9.2f} {b:9.2f} {lo:6.2f} {hi:6.2f}")
