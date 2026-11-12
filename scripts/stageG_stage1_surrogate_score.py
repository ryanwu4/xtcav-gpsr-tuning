"""Score a stage-1 surrogate (twobunch-s2e-rl trained/energyfb_stage1_mfff_<tag>_2026-11-11) on rows it never
trained on, for the scaling study (Ryan 11-11): beam numbers at the surrogate's output plane (MFFF) from sampled
clouds against the Bmad clouds of the same rows.

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_stage1_surrogate_score.py --tag full [--ckpt final_ema.ckpt]
-> results/stageG/stage1/surrogate/<tag>.json

Test sets: "holdout" = the 288 stage-1 rows on held-out injector points; "e331" = the 237 E331 prior-state scan
steps tracked in the same set-up (data/s2e_efb5_E331_prior, table processed/efb5_E331_prior_mfff_P4096_2026-11-11).
Rows need both bunches density-valid. Per quantity: spacing, energy difference and the transverse position / angle
offsets between the bunch centroids as rms / mean-absolute error and bias; bunch length, transverse sizes, normalized emittances and energy spread per bunch as the rms error of the
log ratio, quoted as a relative error (exp(rms) - 1), with the median ratio as the bias; emittances both as the
full rms value (norm_emit) and as the 90 % core (core_emit, our standard). Truth uses the table's
4,096 particles per bunch, the surrogate N_SAMPLE sampled particles, both through twobunch_cnf.properties.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from twobunch_cnf.dataset import SCALER_KEYS, TwoBunchFlowDataset
from twobunch_cnf.model import load_flow
from twobunch_cnf.properties import inter_bunch, per_bunch

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
D = "2026-11-11"
TABLES = {"holdout": TB / f"processed/energyfb_stage1_mfff_P4096_{D}.h5", "e331": TB / f"processed/efb5_E331_prior_mfff_P4096_{D}.h5"}
N_SAMPLE = 4096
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
def score(model, table, rows_mask, dev, batch=32):
    ds = TwoBunchFlowDataset(str(table), scaler={k: getattr(model, k).detach().cpu().tolist() for k in SCALER_KEYS})
    import h5py
    with h5py.File(table) as h:
        hold = h["holdout"][...].astype(bool)
    use = np.flatnonzero((hold if rows_mask == "holdout" else np.ones(len(ds), bool)) & ds.drive_density.numpy() & ds.witness_density.numpy())
    sc = {0: (model.drive_mean, model.drive_std), 1: (model.witness_mean, model.witness_std)}
    pred, true = {}, {}
    g = torch.Generator(device=dev).manual_seed(0)
    for i0 in range(0, len(use), batch):
        idx = use[i0:i0 + batch]
        k = ds.knobs[idx].to(dev)
        p = observables_with_core(model.sample_bunch(k, 0, N_SAMPLE, generator=g), model.sample_bunch(k, 1, N_SAMPLE, generator=g))
        td, tw = (ds.drive[idx].to(dev) * sc[0][1] + sc[0][0]), (ds.witness[idx].to(dev) * sc[1][1] + sc[1][0])
        t = observables_with_core(td, tw)
        for key in list(ABS) + [f"{b}_{q}" for b in ("drive", "witness") for q in REL]:
            pred.setdefault(key, []).append(p[key].double().cpu().numpy()); true.setdefault(key, []).append(t[key].double().cpu().numpy())
    out = {"n": int(len(use))}
    for key, unit in ABS.items():
        e = unit * (np.concatenate(pred[key]) - np.concatenate(true[key]))
        out[key] = {"rms": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))), "bias": float(np.median(e)),
                    "truth_std": float(unit * np.std(np.concatenate(true[key])))}
    for b in ("drive", "witness"):
        for q in REL:
            r = np.log(np.abs(np.concatenate(pred[f"{b}_{q}"])) / np.abs(np.concatenate(true[f"{b}_{q}"])))
            out[f"{b}_{q}"] = {"rel_rms": float(np.exp(np.sqrt(np.mean(r**2))) - 1), "ratio_median": float(np.exp(np.median(r))),
                               "truth_log_std": float(np.std(np.log(np.abs(np.concatenate(true[f"{b}_{q}"])))))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="final_ema.ckpt", help="file in the run's checkpoints/ (or a path)")
    ap.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    run = TB / f"trained/energyfb_stage1_mfff_{a.tag}_{D}"
    if a.ckpt == "best":                                       # the saved checkpoint with the lowest validation metric
        ckpt = min((run / "checkpoints").glob("best-*.ckpt"), key=lambda q: float(q.stem.rsplit("=", 1)[1]))
    else:
        ckpt = Path(a.ckpt) if "/" in a.ckpt else run / "checkpoints" / a.ckpt
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_flow(str(ckpt), map_location=dev).to(dev).eval()
    roles = json.loads((TB / f"processed/energyfb_stage1_mfff_P4096_{D}_roles{'' if a.tag == 'full' else '_' + a.tag}.json").read_text())["roles"]
    res = {"tag": a.tag, "ckpt": str(ckpt), "n_train_rows": sum(v == "train" for v in roles.values()), "n_sample": N_SAMPLE,
           "sets": {name: score(model, t, name, dev) for name, t in TABLES.items()}}
    out = XG / "results" / "stageG" / "stage1" / "surrogate"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.out_tag or a.tag}.json").write_text(json.dumps(res, indent=1))
    for name, s in res["sets"].items():
        print(f"{a.tag} [{name}, n {s['n']}] spacing rms {s['bunch_spacing']['rms']:.1f} um (mae {s['bunch_spacing']['mae']:.1f}, bias {s['bunch_spacing']['bias']:+.1f}; truth varies {s['bunch_spacing']['truth_std']:.0f}) | "
              + " | ".join(f"{b[0]} {q} {100 * s[f'{b}_{q}']['rel_rms']:.0f} % (x{s[f'{b}_{q}']['ratio_median']:.2f})" for q in REL for b in ("drive", "witness")))


if __name__ == "__main__":
    main()
