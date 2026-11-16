"""Score a stage-1 surrogate (twobunch-s2e-rl trained/energyfb_stage1_mfff_<tag>_2026-11-11) on rows it never
trained on: beam numbers from sampled clouds against the Bmad clouds of the same rows, compared at XTCAVF by
default (Ryan 11-12): the model's MFFF samples and Bmad's MFFF clouds both go through the final-focus stretch
(xtcav_segment.mfff, the stage-1 rows' fixed FF settings) first. --plane MFFF scores at the model's own plane.

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_stage1_surrogate_score.py --tag full [--ckpt final_ema.ckpt]
-> results/stageG/stage1/surrogate/<tag>.json

Test sets: "holdout" = the 288 stage-1 rows on held-out injector points; "e331" = the 237 E331 prior-state scan
steps tracked in the same set-up (data/s2e_efb5_E331_prior, table processed/efb5_E331_prior_mfff_P4096_2026-11-11).
"holdout_2a" (and later batches, BATCH_SETS) = the rows on a broader-generation batch's held-out new injector points.
Rows need both bunches density-valid. Per quantity:
  size of the error   spacing, energy difference and the transverse position / angle offsets between the bunch
                      centroids as rms / mean-absolute error and bias; bunch length, transverse sizes, emittances
                      (full rms, and the 90 % core = our standard) and energy spread per bunch as the rms error of
                      the log ratio, quoted as a relative error (exp(rms) - 1), with the median ratio as the bias;
                      skill = 1 - (error / spread of the truth over the rows)^2
  ranking (Ryan 11-12: does the model order settings correctly, i.e. point a tuner the right way)
                      spearman = rank correlation of prediction and truth over the rows; pair_order = share of
                      row pairs the model orders as Bmad does (0.5 = chance); on the E331 steps also
                      scan_spearman = the median over the 12 runs of the rank correlation along each L2 scan
                      (the local trend a tuner would follow)
Truth uses the table's 4,096 particles per bunch, the surrogate N_SAMPLE sampled particles, both through
twobunch_cnf.properties.
"""
import argparse
import json
from pathlib import Path

import os
import sys

import h5py
import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from twobunch_cnf.dataset import SCALER_KEYS, TwoBunchFlowDataset
from twobunch_cnf.model import load_flow
from twobunch_cnf.properties import inter_bunch, per_bunch

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
D = "2026-11-11"
TABLES = {"holdout": TB / f"processed/energyfb_stage1_mfff_P4096_{D}.h5", "e331": TB / f"processed/efb5_E331_prior_mfff_P4096_{D}.h5"}
# Further test sets (Ryan 11-13): the held-out injector points of each broader-generation batch, scored separately
# (rows on the batch's held-out new injector points; their golden-injector partner rows left out). name -> (merged
# table, campaign); a set is used once its table's _roles.json exists (written last when a table is built).
BATCH_SETS = {"holdout_2a": (TB / "processed/energyfb_stage1_2a_mfff_P4096_2026-11-13.h5", "energyfb_stage2a_2026-11-12"),
              "holdout_2b": (TB / "processed/energyfb_stage1_2ab_mfff_P4096_2026-11-14.h5", "energyfb_stage2b_2026-11-12"),
              "holdout_2c": (TB / "processed/energyfb_stage1_2abc_mfff_P4096_2026-11-14.h5", "energyfb_stage2c_2026-11-12")}
N_SAMPLE = 4096
_SEG = {}


def to_xtcavf(drive, witness):
    """(B, n, 6) MFFF clouds of the two bunches -> the same at XTCAVF, through the final-focus stretch at the
    stage-1 rows' fixed FF settings (differentiable optics, validated against Bmad; docs/stageG_log.md 11-05)."""
    if not _SEG:
        os.environ.setdefault("XTCAV_TWOBUNCH_ROOT", str(TB / ".worktrees" / "stageG_mfff"))
        sys.path.insert(0, str(XG / "src"))
        from xtcav_gpsr_tuning.convert import beam_to_cloud, cloud_to_beam
        from xtcav_segment.mfff import FF_KNOBS, ff_segment
        from xtcav_segment.segment import load_spec, spec_path
        spec = load_spec(spec_path("mfff_xtcavf"))
        fixed = json.loads((TB / "data/energyfb_stage1_2026-11-10/stage1.json").read_text())["fixed"]
        _SEG.update(seg=ff_segment(spec, {k: fixed[k] for k in FF_KNOBS}, +1, device=drive.device), e_ref=float(spec["meta"]["ref_energy_eV"]),
                    b2c=beam_to_cloud, c2b=cloud_to_beam)
    n = drive.shape[1]
    q = torch.full((drive.shape[0], 2 * n), 1e-12 / n, dtype=torch.float64, device=drive.device)
    cloud = _SEG["b2c"](_SEG["seg"].track(_SEG["c2b"](torch.cat([drive, witness], 1).double(), _SEG["e_ref"], q, device=drive.device)))
    return cloud[:, :n], cloud[:, n:]
ABS = {"bunch_spacing": 1e6, "energy_difference": 1e-6,                      # -> um, MeV
       "x_offset": 1e6, "xp_offset": 1e6, "y_offset": 1e6, "yp_offset": 1e6}   # drive minus witness centroid: um, urad
REL = ["sigma_z", "sigma_x", "sigma_y", "norm_emit_x", "norm_emit_y", "core_emit_x", "core_emit_y", "energy_spread"]
MC2 = 510998.95


def core_emit(parts, a, frac=0.9):
    """Normalized emittance of the 90 % core in one plane (a = 0 for x, 1 for y): our emittance standard,
    pmd-beamphysics P.twiss(plane, fraction=0.9), in torch for a batch (checked against pmd on a Bmad beam). As pmd:
    the single-particle amplitude J from (u, p_u / mc) with the whole bunch's Twiss parameters, the fraction with
    the smallest J kept, then the emittance of those with the linear energy correlation (dispersion) removed, times
    their mean momentum / mc. (B,)"""
    u, pu = parts[..., a], parts[..., 3 + a]
    cov = lambda x, y: ((x - x.mean(1, keepdim=True)) * (y - y.mean(1, keepdim=True))).sum(1, keepdim=True) / (x.shape[1] - 1)
    pn = pu / MC2
    suu, spp, sup = cov(u, u), cov(pn, pn), cov(u, pn)
    amp = spp * u**2 - 2 * sup * u * pn + suu * pn**2                      # proportional to J (same ordering)
    keep = torch.argsort(amp, dim=1)[:, : int(frac * u.shape[1])]
    c = parts.gather(1, keep.unsqueeze(-1).expand(-1, -1, 6))
    ptot = torch.sqrt((c[..., 3:] ** 2).sum(-1)); pm = ptot.mean(1, keepdim=True)
    x, xp, d = c[..., a], c[..., 3 + a] / pm, ptot / pm
    d2, xd, pd = cov(d, d), cov(x, d), cov(xp, d)
    eb, eg, ea = cov(x, x) - xd**2 / d2, cov(xp, xp) - pd**2 / d2, -cov(x, xp) + xd * pd / d2
    return (torch.sqrt((eb * eg - ea**2).clamp_min(0)) * pm / MC2).squeeze(1)


def observables_with_core(drive, witness):
    out = {**{f"drive_{a}": b for a, b in per_bunch(drive).items()}, **{f"witness_{a}": b for a, b in per_bunch(witness).items()}, **inter_bunch(drive, witness)}
    for name, parts in (("drive", drive), ("witness", witness)):
        out[f"{name}_core_emit_x"], out[f"{name}_core_emit_y"] = core_emit(parts.double(), 0), core_emit(parts.double(), 1)
    for a, nm in ((0, "x"), (1, "y")):                           # signed transverse offsets between the bunches (x is the streak axis)
        out[f"{nm}_offset"] = drive[..., a].mean(1) - witness[..., a].mean(1)
        out[f"{nm}p_offset"] = (drive[..., 3 + a] / drive[..., 5]).mean(1) - (witness[..., 3 + a] / witness[..., 5]).mean(1)
    return out


@torch.no_grad()
def score(model, table, rows_mask, dev, plane="XTCAVF", runs=None, batch=32, campaign=None, rows=None):
    ds = TwoBunchFlowDataset(str(table), scaler={k: getattr(model, k).detach().cpu().tolist() for k in SCALER_KEYS})
    with h5py.File(table) as h:
        hold = h["holdout"][...].astype(bool)
        if campaign is not None:
            hold &= (h["campaign"][...] == str(h.attrs["campaigns"]).split(",").index(campaign)) & ~h["injector_golden"][...].astype(bool)
    use = np.flatnonzero((hold if rows_mask.startswith("holdout") else np.ones(len(ds), bool)) & ds.drive_density.numpy() & ds.witness_density.numpy())
    if rows is not None:                                       # explicit row indices (e.g. one probe of a merged probe table)
        use = np.intersect1d(use, rows)
    sc = {0: (model.drive_mean, model.drive_std), 1: (model.witness_mean, model.witness_std)}
    pred, true = {}, {}
    g = torch.Generator(device=dev).manual_seed(0)
    for i0 in range(0, len(use), batch):
        idx = use[i0:i0 + batch]
        k = ds.knobs[idx].to(dev)
        pd_, pw = model.sample_bunch(k, 0, N_SAMPLE, generator=g), model.sample_bunch(k, 1, N_SAMPLE, generator=g)
        td, tw = (ds.drive[idx].to(dev) * sc[0][1] + sc[0][0]), (ds.witness[idx].to(dev) * sc[1][1] + sc[1][0])
        if plane == "XTCAVF":
            (pd_, pw), (td, tw) = to_xtcavf(pd_, pw), to_xtcavf(td, tw)
        p, t = observables_with_core(pd_, pw), observables_with_core(td, tw)
        for key in list(ABS) + [f"{b}_{q}" for b in ("drive", "witness") for q in REL]:
            pred.setdefault(key, []).append(p[key].double().cpu().numpy()); true.setdefault(key, []).append(t[key].double().cpu().numpy())
    out = {"n": int(len(use))}
    run = None
    if runs is not None:
        with h5py.File(table) as h:
            run = np.array([runs.get(int(i), "") for i in h["idx"][...][use]])

    def rank(pv, tv):
        r = {"spearman": float(spearmanr(pv, tv).statistic), "pair_order": float((kendalltau(pv, tv).statistic + 1) / 2)}
        if run is not None:
            r["scan_spearman"] = float(np.median([spearmanr(pv[run == u], tv[run == u]).statistic for u in np.unique(run) if (run == u).sum() >= 5]))
        return r

    for key, unit in ABS.items():
        pv, tv = unit * np.concatenate(pred[key]), unit * np.concatenate(true[key]); e = pv - tv
        out[key] = {"rms": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))), "bias": float(np.median(e)), "truth_std": float(np.std(tv)),
                    "skill": float(1 - np.mean(e**2) / np.var(tv)), **rank(pv, tv)}
    for b in ("drive", "witness"):
        for q in REL:
            pv, tv = np.log(np.abs(np.concatenate(pred[f"{b}_{q}"]))), np.log(np.abs(np.concatenate(true[f"{b}_{q}"]))); r = pv - tv
            out[f"{b}_{q}"] = {"rel_rms": float(np.exp(np.sqrt(np.mean(r**2))) - 1), "ratio_median": float(np.exp(np.median(r))), "truth_log_std": float(np.std(tv)),
                               "skill": float(1 - np.mean(r**2) / np.var(tv)), **rank(pv, tv)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="final_ema.ckpt", help="file in the run's checkpoints/ (or a path)")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--plane", choices=["XTCAVF", "MFFF"], default="XTCAVF", help="where the beams are compared (MFFF = the model's own plane)")
    a = ap.parse_args()
    run = TB / f"trained/energyfb_stage1_mfff_{a.tag}_{D}"
    if a.ckpt == "best":                                       # the saved checkpoint with the lowest validation metric
        ckpt = min((run / "checkpoints").glob("best-*.ckpt"), key=lambda q: float(q.stem.rsplit("=", 1)[1]))
    else:
        ckpt = Path(a.ckpt) if "/" in a.ckpt else run / "checkpoints" / a.ckpt
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_flow(str(ckpt), map_location=dev).to(dev).eval()
    roles = json.loads((TB / f"processed/energyfb_stage1_mfff_P4096_{D}_roles{'' if a.tag == 'full' else '_' + a.tag}.json").read_text())["roles"]
    probe = json.loads((XG / "data/s2e_efb5_E331_prior/probe.json").read_text())
    runs = {"holdout": None, "e331": {r["idx"]: r["run"] for r in probe["rows"]}}
    res = {"tag": a.tag, "ckpt": str(ckpt), "n_train_rows": sum(v == "train" for v in roles.values()), "n_sample": N_SAMPLE, "plane": a.plane,
           "sets": {name: score(model, t, name, dev, a.plane, runs[name]) for name, t in TABLES.items()}}
    for name, (t, camp) in BATCH_SETS.items():
        if Path(str(t)[:-3] + "_roles.json").exists():
            res["sets"][name] = score(model, t, name, dev, a.plane, campaign=camp)
    out = XG / "results" / "stageG" / "stage1" / "surrogate"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.out_tag or a.tag}.json").write_text(json.dumps(res, indent=1))
    for name, s in res["sets"].items():
        print(f"{a.tag} at {a.plane} [{name}, n {s['n']}] spacing {s['bunch_spacing']['rms']:.1f} um (rank {s['bunch_spacing']['spearman']:.2f}) | x offset {s['x_offset']['rms']:.0f} um "
              f"(skill {s['x_offset']['skill']:+.2f}, rank {s['x_offset']['spearman']:.2f}) | "
              + " | ".join(f"{b[0]} {q} {100 * s[f'{b}_{q}']['rel_rms']:.0f} % (rank {s[f'{b}_{q}']['spearman']:.2f})" for q in ("sigma_z", "sigma_x", "sigma_y", "core_emit_x") for b in ("drive", "witness")))


if __name__ == "__main__":
    main()
