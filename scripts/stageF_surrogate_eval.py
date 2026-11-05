"""Stage F surrogates, per campaign: each model on the pooled table's old val / test rows (c_b3w2's own, unchanged roles)
and on the Stage F val rows and test injectors (holdout). The pooled run's val metric mixes old and new rows, so it does
not compare with c_b3w2's; this does. c_b3w2 itself enters as its exact 39-knob widening (stageF_widen_cnf.py), which
reproduces it on the old rows and sees a Stage F row's two pulse lengths through their mean (Q6E ignored).

Per subset, rows with both bunches dense:
  spacing      mean signed error, MAE, rms [um]; full-particle truth. The spacing changes sign inside the box, so
               the separation excess is taken where |true| > 50 um: mean of sign(true) (pred - true) [um] (+ = model
               separation larger) and the median pred / true
  pair delta   rms over the subset's pairs of (predicted - true) injector effect on the spacing [um] (val_paired_delta)
  sigma_z      drive / witness median |relative error|; truth
  dE           energy difference MAE [MeV]; truth centroids (pz)
  emit         drive / witness eps_n,x median |log10 ratio|; table subsample (same definition both sides)
and over all rows of the subset: witness transmission MAE (viable rows) and survival AUC.

  python scripts/stageF_surrogate_eval.py --table <pooled>.h5 --model NAME=<ckpt> [--model NAME=<ckpt> ...] --out <json>
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from twobunch_cnf.artifacts import flow_knob_space
from twobunch_cnf.dataset import TwoBunchFlowDataModule
from twobunch_cnf.model import load_flow
from twobunch_cnf.properties import per_bunch

ROLE_MAP = "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/role_map_ftc_s0_2026-10-16.json"
NEW = "stageF_2026-11-04"
OBS = ("bunch_spacing", "drive_sigma_z", "witness_sigma_z", "energy_difference", "drive_norm_emit_x",
       "witness_norm_emit_x", "T_witness", "p_surv")


@torch.no_grad()
def predict(model, knobs, n, device):
    torch.manual_seed(1)  # the beam-latent draws use the global generator
    g = torch.Generator().manual_seed(0)
    zd, zw = (torch.randn(n, model.latent_dim, generator=g).to(device) for _ in range(2))
    out = {k: [] for k in OBS}
    for b in range(0, len(knobs), 64):
        o = model.observables(knobs[b:b + 64].to(device), n=n, z_drive=zd, z_witness=zw)
        for k in OBS:
            out[k].append(o[k].double().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def subset_metrics(rows, p, t, pairs):
    """p, t: predicted / true per row of `rows` (dicts of arrays); pairs: (point, ref) table indices."""
    pos = {r: i for i, r in enumerate(rows)}
    ok = t["both"]
    m = {"rows": len(rows), "both_dense": int(ok.sum())}
    e = 1e6 * (p["bunch_spacing"] - t["bunch_spacing"])[ok]
    m.update(spacing_bias_um=e.mean(), spacing_mae_um=np.abs(e).mean(), spacing_rms_um=np.sqrt((e ** 2).mean()))
    ts, ps = 1e6 * t["bunch_spacing"][ok], 1e6 * p["bunch_spacing"][ok]
    far = np.abs(ts) > 50
    if far.any():
        m.update(sep_rows=int(far.sum()), sep_excess_um=(np.sign(ts) * (ps - ts))[far].mean(),
                 sep_ratio_med=np.median(ps[far] / ts[far]))
    pr = [(pos[a], pos[b]) for a, b in pairs if a in pos and b in pos and ok[pos[a]] and ok[pos[b]]]
    if pr:
        a, b = np.array(pr).T
        d = 1e6 * ((p["bunch_spacing"][a] - p["bunch_spacing"][b]) - (t["bunch_spacing"][a] - t["bunch_spacing"][b]))
        sig = 1e6 * (t["bunch_spacing"][a] - t["bunch_spacing"][b])
        m.update(pairs=len(pr), pair_delta_rms_um=np.sqrt((d ** 2).mean()), pair_signal_rms_um=np.sqrt((sig ** 2).mean()))
    for k in ("drive_sigma_z", "witness_sigma_z"):
        m[f"{k}_med_rel_err"] = np.median(np.abs(p[k][ok] / t[k][ok] - 1))
    m["dE_mae_MeV"] = 1e-6 * np.abs(p["energy_difference"] - t["energy_difference"])[ok].mean()
    for k in ("drive_norm_emit_x", "witness_norm_emit_x"):
        m[f"{k}_med_abs_log10"] = np.median(np.abs(np.log10(np.abs(p[k][ok]) / np.abs(t[k][ok]))))
    v = t["witness_viable"]
    m["T_witness_mae"] = np.abs(p["T_witness"] - t["witness_frac"])[v].mean()
    m["survival_auc"] = roc_auc_score(v, p["p_surv"]) if 0 < v.sum() < len(v) else None
    return {k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--truth", help="default: <table>_truth.h5")
    ap.add_argument("--model", action="append", required=True, help="NAME=checkpoint (the pooled 39-knob frame)")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="metrics json")
    a = ap.parse_args()
    roles = json.loads(Path(ROLE_MAP).read_text())["roles"]
    dm = TwoBunchFlowDataModule(processed_h5=a.table, split="group", orig_split=roles)
    dm.setup()
    ds, norm = dm.full, dm.full.norm
    with h5py.File(a.table) as h:
        names = h.attrs["campaigns"].split(",")
        key, ref = h["pair_key"][...], h["pair_ref"][...]
    with h5py.File(a.truth or a.table.replace(".h5", "_truth.h5")) as h:
        tr = {k: h[k][...] for k in ("bunch_spacing", "drive_sigma_z", "witness_sigma_z", "drive_centroid", "witness_centroid")}
    camp = ds.row_campaign
    new = camp == names.index(NEW)
    val, test = np.asarray(dm.val.indices), np.asarray(dm.test.indices)
    subsets = {"old val": val[~new[val]], "old test": test[~new[test]],
               "stageF val": val[new[val]], "stageF test": test[new[test]]}
    for c in np.unique(camp):  # val + test by campaign, for the spacing columns
        subsets[f"  {names[c]}"] = np.sort(np.concatenate([val[camp[val] == c], test[camp[test] == c]]))
    by = {}
    for i in np.flatnonzero(key >= 0):
        by.setdefault(int(key[i]), {})["ref" if ref[i] else "pt"] = i
    pairs = [(d["pt"], d["ref"]) for d in by.values() if len(d) == 2]

    rows_all = np.unique(np.concatenate(list(subsets.values())))
    dmn, dsd = (torch.tensor(norm[k]) for k in ("drive_mean", "drive_std"))
    wmn, wsd = (torch.tensor(norm[k]) for k in ("witness_mean", "witness_std"))
    sub_d = per_bunch((ds.drive[rows_all] * dsd + dmn).double())
    sub_w = per_bunch((ds.witness[rows_all] * wsd + wmn).double())
    truth = {"bunch_spacing": tr["bunch_spacing"][rows_all], "drive_sigma_z": tr["drive_sigma_z"][rows_all],
             "witness_sigma_z": tr["witness_sigma_z"][rows_all],
             "energy_difference": tr["drive_centroid"][rows_all, 5] - tr["witness_centroid"][rows_all, 5],
             "drive_norm_emit_x": sub_d["norm_emit_x"].numpy(), "witness_norm_emit_x": sub_w["norm_emit_x"].numpy(),
             "both": (ds.drive_density[rows_all] & ds.witness_density[rows_all]).numpy(),
             "witness_viable": ds.witness_viable[rows_all].numpy(), "witness_frac": ds.witness_frac[rows_all].numpy()}
    truth["both"] &= np.isfinite(truth["bunch_spacing"])
    pos = {r: i for i, r in enumerate(rows_all)}

    report = {"table": a.table, "subset_rows": {k: len(v) for k, v in subsets.items()}, "models": {}}
    for spec in a.model:
        name, ck = spec.split("=", 1)
        model = load_flow(ck, map_location=a.device).to(a.device).eval()
        ks = flow_knob_space(model)
        if list(ks.keys) != list(norm["knob_keys"]) or not (np.allclose(ks.low, norm["knob_low"], rtol=1e-6)
                                                            and np.allclose(ks.high, norm["knob_high"], rtol=1e-6)):
            raise SystemExit(f"{name}: knob frame differs from the table's")
        pred = predict(model, ds.knobs[rows_all], a.n, a.device)
        report["models"][name] = {"ckpt": ck, "subsets": {}}
        for sname, rows in subsets.items():
            ix = np.array([pos[r] for r in rows], int)
            report["models"][name]["subsets"][sname] = subset_metrics(
                list(rows), {k: v[ix] for k, v in pred.items()}, {k: v[ix] for k, v in truth.items()}, pairs)
        del model
        torch.cuda.empty_cache()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    cols = [("spacing_mae_um", "sp MAE", "{:.2f}"), ("sep_excess_um", "sep exc", "{:+.2f}"),
            ("sep_ratio_med", "sep p/t", "{:.3f}"),
            ("pair_delta_rms_um", "pair d", "{:.2f}"), ("drive_sigma_z_med_rel_err", "D sz", "{:.3f}"),
            ("witness_sigma_z_med_rel_err", "W sz", "{:.3f}"), ("dE_mae_MeV", "dE MeV", "{:.2f}"),
            ("drive_norm_emit_x_med_abs_log10", "D em", "{:.3f}"), ("witness_norm_emit_x_med_abs_log10", "W em", "{:.3f}"),
            ("T_witness_mae", "T_w", "{:.3f}"), ("survival_auc", "AUC", "{:.3f}")]
    for sname in subsets:
        print(f"\n{sname.strip()} ({len(subsets[sname])} rows)")
        print(f"  {'model':16s}" + "".join(f"{c[1]:>9s}" for c in cols))
        for name, r in report["models"].items():
            s = r["subsets"][sname]
            print(f"  {name:16s}" + "".join(f"{(c[2].format(s[c[0]]) if s.get(c[0]) is not None else '-'):>9s}" for c in cols))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
