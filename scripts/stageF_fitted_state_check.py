"""Read-only: at a fitted E331 state, the surrogate's bunch-frame spacing per scan step vs the measured separation
(nominal cal) and vs the Bmad truth of the nearest Stage F table rows; and whether the fitted knobs sit inside
the Stage F rows' range.  python scripts/stageF_fitted_state_check.py <fit json>  (E331 single-session fit; settings from the JSON)"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

fit_json = sys.argv[1]
d = json.loads(Path(fit_json).read_text())
best = min(d["fits"], key=lambda x: x["final_img_loss"])
F.configure_from_fit(d)
_, _, models, tgts, metas, runs_of = F.make_models(["E331"], "A", "full", "cpu")
F.load_state(models, best["state"])
m, meta = models[0], metas[0]
assert abs(float(m.veff_fraction().detach()) - best["per_run"]["E331/16021"]["veff_frac"]) < 1e-9
with torch.no_grad():
    k = m.knobs().double()                                             # (rows, 39) flow frame
    flow = m.s.flow
    torch.manual_seed(1)
    obs = flow.observables(k.float(), n=4096)
    from twobunch_cnf.properties import inter_bunch
    kf32 = k.float()
    sp_fit = []
    for b in range(0, len(kf32), 64):  # the fit's own beam: its frozen base samples, latent at the prior mean
        kb = kf32[b:b + 64]
        dr, wi = (flow.sample_bunch(kb, j, m.n, z=z.to(kb), s=flow.latent_prior_params(kb, j)[0])
                  for j, z in ((0, m.zd), (1, m.zw)))
        sp_fit.append(inter_bunch(dr.double(), wi.double())["bunch_spacing"])
sp_model = 1e6 * obs["bunch_spacing"].double().numpy()
sp_fitbeam = 1e6 * torch.cat(sp_fit).numpy()
print("fit-beam (mean latent) vs sampled-latent |spacing|, median ratio:", float(np.median(np.abs(sp_fitbeam) / np.abs(sp_model))))

rows = {(q["run"], q["step"]): q for q in d["score_full"]["rows"] if q["session"] == "E331"}
keyed = [(q["run"], q["step"]) for q in meta]
sep_meas = np.array([rows[r]["sep_meas_um"] for r in keyed])
sep_img = np.array([rows[r]["sep_model_um"] for r in keyed])
spec = {r["run"]: r for r in runs_of[0]}
cat = np.array(["fit" if s in spec[r]["window"] else "held" if s in spec[r]["heldout"] else "out" for r, s in keyed])

TAB = "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/xtcav24f_pool_P4096_2026-11-05.h5"
from twobunch_cnf.dataset import TwoBunchFlowDataModule  # noqa: E402
roles = json.loads(Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/role_map_ftc_s0_2026-10-16.json").read_text())["roles"]
dm = TwoBunchFlowDataModule(processed_h5=TAB, split="group", orig_split=roles)
dm.setup()
ds = dm.full
with h5py.File(TAB) as h:
    names = h.attrs["campaigns"].split(",")
with h5py.File(TAB.replace(".h5", "_truth.h5")) as h:
    tsp = 1e6 * h["bunch_spacing"][...]
kn = ds.knobs.double()
print("table knob range", float(kn.min()), float(kn.max()), "| fitted knob range", float(k.min()), float(k.max()))
newr = np.flatnonzero(ds.row_campaign == names.index("stageF_2026-11-04"))
kf = kn[newr]
lo, hi = kf.min(0).values, kf.max(0).values
keys = list(ds.norm["knob_keys"])
out_mask = (k < lo - 1e-6) | (k > hi + 1e-6)
print(f"\nfitted rows {k.shape[0]}; rows with any knob outside the Stage F rows' range: {int(out_mask.any(1).sum())}")
for j in np.flatnonzero(out_mask.any(0).numpy()):
    print(f"  {keys[j]}: StageF [{lo[j]:.3f}, {hi[j]:.3f}], fitted [{k[:, j].min():.3f}, {k[:, j].max():.3f}] "
          f"({int(out_mask[:, j].sum())} rows out)")
dist = torch.cdist(k, kf)                                               # u-space, all 39 knobs
nn_d, nn_i = dist.topk(5, largest=False)
nn_rows = newr[nn_i.numpy()]
nn_truth = tsp[nn_rows]
spread = torch.cdist(kf[:500], kf[:500])
print(f"nearest Stage F row distance: median {nn_d[:, 0].median():.3f} (typical Stage F row-to-nn {spread.topk(2, largest=False).values[:, 1].median():.3f})")
with torch.no_grad():
    torch.manual_seed(1)
    o2 = flow.observables(kn[np.unique(nn_rows)].float(), n=4096)
pm = dict(zip(np.unique(nn_rows), 1e6 * o2["bunch_spacing"].double().numpy()))
nn_pred = np.vectorize(pm.get)(nn_rows)

vf = float(m.veff_fraction())
print(f"\nveff_frac {vf:+.3f}; per run, fitted-window medians [um]:")
print(f"  {'run':6s} {'|model sp|':>10s} {'img sep':>8s} {'meas':>8s} {'model/meas':>10s} {'img/(1+v)':>9s} "
      f"{'nn truth':>9s} {'nn pred':>8s} {'nn d':>6s}")
allr = []
for run in dict.fromkeys(r for r, _ in keyed):
    s = np.array([r == run for r, _ in keyed]) & (cat == "fit") & (sep_meas > 0)
    if not s.any():
        continue
    a = np.abs(sp_model[s])
    r_ = np.median(a / sep_meas[s])
    allr.append(r_)
    print(f"  {run:6s} {np.median(a):10.1f} {np.median(sep_img[s]):8.1f} {np.median(sep_meas[s]):8.1f} {r_:10.2f} "
          f"{np.median(sep_img[s]) / (1 + vf):9.1f} {np.median(np.abs(nn_truth[s, 0])):9.1f} "
          f"{np.median(np.abs(nn_pred[s, 0])):8.1f} {np.median(nn_d[s, 0].numpy()):6.3f}")
print(f"median over runs of model bunch-frame |spacing| / measured: {np.median(allr):.2f}")
s = (cat == "fit") & (sep_meas > 0)
print(f"fitted-window steps, all runs: |spacing| sampled latent / meas {np.median(np.abs(sp_model[s]) / sep_meas[s]):.2f}, "
      f"fit beam / meas {np.median(np.abs(sp_fitbeam[s]) / sep_meas[s]):.2f}, "
      f"energy-gated image sep at nominal streak / meas {np.median(sep_img[s] / (1 + vf) / sep_meas[s]):.2f}")
s = (cat == "fit") & (sep_meas > 0)
print(f"nearest-5 Stage F rows, fitted-window steps: median |truth| {np.median(np.abs(nn_truth[s])):.1f} um, "
      f"median |pred| {np.median(np.abs(nn_pred[s])):.1f} um, median pred/truth {np.median(nn_pred[s] / nn_truth[s]):.3f}")
