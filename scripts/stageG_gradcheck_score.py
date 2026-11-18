"""Finite-difference gradient check: the surrogate's response to each input against Bmad's (campaign from
scripts/stageG_gradcheck_make.py: six base points, each of the 35 inputs stepped down and up by 5 % of its range).

For every base point and input, the change of each beam number between the down and the up row,
  Bmad    from the tracked MFFF beams (all macroparticles: both bunches cut to the smaller bunch's count)
  model   sampled at the same two input rows with the same random draws (N_MODEL particles per bunch)
both propagated MFFF -> XTCAVF as in scripts/stageG_stage1_surrogate_score.py, same beam numbers. Changes are
differences for spacing / offsets / energy difference and log ratios for sizes, lengths, emittances, energy spreads.
Bmad's particle noise on a change: the same change from two disjoint halves of each beam, sigma = rms(half A - half B) / 2.

Per beam number, over the 6 x 35 (base point, input) changes:
  significant        changes with |Bmad| > 3 sigma; sign = share of those where the model has Bmad's sign
  slope, r           least-squares slope through the origin and correlation of model against Bmad (1 = right size)
  direction          cosine between the model's and Bmad's 35-vector of changes at a base point (all inputs stepped by
                     the same share of their range), median and minimum over the base points: does the model point the
                     way Bmad does when tuning this number
  rank               rank correlation of the 35 changes at a base point, median over the base points

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_gradcheck_score.py --name s2e_gradcheck_2026-11-17 --tag with2abc_tw512_long
-> results/stageG/gradcheck/<name>_<tag>.{json,txt}
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from pmd_beamphysics import ParticleGroup
from scipy.stats import spearmanr
from twobunch_cnf.beam_io import stack_coords
from twobunch_cnf.model import load_flow

XG = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score", XG / "scripts" / "stageG_stage1_surrogate_score.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
KEYS = list(S.ABS) + [f"{b}_{q}" for b in ("drive", "witness") for q in S.REL]
N_MODEL = 16384
LABEL = {"bunch_spacing": "spacing", "energy_difference": "energy difference", "x_offset": "x offset", "xp_offset": "x angle offset", "y_offset": "y offset",
         "yp_offset": "y angle offset", "sigma_z": "bunch length", "sigma_x": "x size", "sigma_y": "y size", "norm_emit_x": "x emittance", "norm_emit_y": "y emittance",
         "core_emit_x": "x core emittance", "core_emit_y": "y core emittance", "energy_spread": "energy spread"}


def label(k):
    return LABEL[k] if k in LABEL else f"{k.split('_', 1)[0]} {LABEL[k.split('_', 1)[1]]}"


def numbers(d, w):
    """Beam numbers at XTCAVF of (1, n, 6) MFFF clouds, in the comparison's units (um, urad, MeV; log for the rest)."""
    o = S.observables_with_core(*S.to_xtcavf(d, w))
    return np.array([S.ABS[k] * float(o[k]) if k in S.ABS else float(np.log(abs(float(o[k])))) for k in KEYS])


def bmad_numbers(path, dev, seed):
    P = ParticleGroup(str(path)); w = np.unique(P.weight)
    if len(w) < 2:
        return None
    d, wt = stack_coords(P[P.weight == w[-1]]), stack_coords(P[P.weight == w[0]])
    n = min(len(d), len(wt)) // 2 * 2
    rng = np.random.default_rng(seed)
    d, wt = (torch.tensor(c[rng.permutation(len(c))[:n]], dtype=torch.float32, device=dev)[None] for c in (d, wt))
    h = n // 2
    return {"n": n, "full": numbers(d, wt), "a": numbers(d[:, :h], wt[:, :h]), "b": numbers(d[:, h:], wt[:, h:])}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", required=True, help="trained/energyfb_stage1_mfff_<tag>_2026-11-11")
    a = ap.parse_args()
    dev = "cuda"
    camp = XG / "data" / a.name
    g = json.loads((camp / "gradcheck.json").read_text())
    keys, lo, hi = g["knob_keys"], np.array(g["knob_low"]), np.array(g["knob_high"])
    rows = json.loads((camp / "manifest.json").read_text())
    model = load_flow(str(S.TB / f"trained/energyfb_stage1_mfff_{a.tag}_{S.D}/checkpoints/final_ema.ckpt"), map_location=dev).to(dev).eval()
    assert list(model.hparams.knob_keys) == keys

    def model_numbers(r):
        x = {**r["injector"], **r["knobs"]}
        u = torch.tensor([[(x[k] - l) / (h - l) for k, l, h in zip(keys, lo, hi)]], dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(0)                 # the same draws for every row
        return numbers(model.sample_bunch(u, 0, N_MODEL, generator=gen), model.sample_bunch(u, 1, N_MODEL, generator=gen))

    bm, md, failed = {}, {}, []
    for r in rows:
        js, h5 = camp / f"sample_{r['idx']:05d}.json", camp / f"sample_{r['idx']:05d}_MFFF.h5"
        ok = js.exists() and json.loads(js.read_text()).get("success") and h5.exists()
        b = bmad_numbers(h5, dev, r["idx"]) if ok else None
        if b is None:
            failed.append(r["idx"]); continue
        bm[r["idx"]], md[r["idx"]] = b, model_numbers(r)
    bases = [b["name"] for b in g["bases"]]
    by = {(r["base"], r["delta_key"], r["delta_sign"]): r["idx"] for r in rows}
    nb, nk, nq = len(bases), len(keys), len(KEYS)
    dB, dM, dA, dH = (np.full((nb, nk, nq), np.nan) for _ in range(4))
    for i, b in enumerate(bases):
        for j, k in enumerate(keys):
            m, p = by[(b, k, -1)], by[(b, k, +1)]
            if m in bm and p in bm:
                dB[i, j], dM[i, j] = bm[p]["full"] - bm[m]["full"], md[p] - md[m]
                dA[i, j], dH[i, j] = bm[p]["a"] - bm[m]["a"], bm[p]["b"] - bm[m]["b"]
    sigma = np.sqrt(np.nanmean((dA - dH) ** 2, axis=(0, 1))) / 2
    res = {"campaign": a.name, "tag": a.tag, "n_rows": len(rows), "failed_rows": failed, "bases": bases, "knob_keys": keys, "quantities": KEYS,
           "step_frac_of_range": g["step_frac_of_range"], "sigma": dict(zip(KEYS, sigma.tolist())), "bmad": dB.tolist(), "model": dM.tolist(), "per_quantity": {}, "base_points": {}}
    L = [f"{a.name}, model {a.tag}: {len(rows) - len(failed)} of {len(rows)} rows tracked" + (f" (failed: {failed})" if failed else ""),
         f"changes over a -5 % .. +5 % step of each input's range; {nb} base points x {nk} inputs", "",
         f"{'beam number':28s} {'noise':>8s} {'typical':>8s} {'signif.':>8s} {'sign ok':>8s} {'slope':>6s} {'r':>6s} {'direction (median / min)':>25s} {'rank':>6s}"]
    for q, name in enumerate(KEYS):
        B, M = dB[..., q], dM[..., q]
        ok = np.isfinite(B) & np.isfinite(M)
        sig = ok & (np.abs(B) > 3 * sigma[q])
        cos = [float(np.dot(B[i][ok[i]], M[i][ok[i]]) / (np.linalg.norm(B[i][ok[i]]) * np.linalg.norm(M[i][ok[i]]) + 1e-300)) for i in range(nb)]
        rk = [float(spearmanr(B[i][ok[i]], M[i][ok[i]]).statistic) for i in range(nb)]
        r = {"noise": float(sigma[q]), "typical_bmad_change": float(np.sqrt(np.mean(B[ok] ** 2))), "n_significant": int(sig.sum()), "n": int(ok.sum()),
             "sign_agreement": float(np.mean(np.sign(B[sig]) == np.sign(M[sig]))) if sig.any() else None,
             "slope": float(np.sum(B[ok] * M[ok]) / np.sum(B[ok] ** 2)), "r": float(np.corrcoef(B[ok], M[ok])[0, 1]),
             "rel_error": float(np.sqrt(np.mean((M[ok] - B[ok]) ** 2) / np.mean(B[ok] ** 2))), "direction_cosine": cos, "rank_correlation": rk,
             "top_inputs": [{"input": keys[j], "bmad_rms": float(np.sqrt(np.nanmean(B[:, j] ** 2))), "model_rms": float(np.sqrt(np.nanmean(M[:, j] ** 2))),
                             "sign_agreement": float(np.nanmean(np.sign(B[:, j]) == np.sign(M[:, j])))} for j in np.argsort(-np.sqrt(np.nanmean(B ** 2, 0)))[:6]]}
        res["per_quantity"][name] = r
        f = (lambda v: f"{v:8.1f}") if name in S.ABS else (lambda v: f"{100 * (np.exp(v) - 1):7.1f}%")
        L.append(f"{label(name):28s} {f(r['noise'])} {f(r['typical_bmad_change'])} {r['n_significant']:4d}/{r['n']:3d} "
                 + (f"{100 * r['sign_agreement']:7.0f}%" if r["sign_agreement"] is not None else f"{'-':>8s}")
                 + f" {r['slope']:6.2f} {r['r']:6.2f} {np.median(cos):12.2f} / {min(cos):5.2f}      {np.median(rk):6.2f}")
    L += ["", "largest responses (rms over the base points; Bmad | model), per beam number:"]
    for name in ("bunch_spacing", "x_offset", "y_offset", "drive_sigma_z", "witness_sigma_z", "drive_sigma_x", "witness_sigma_x", "drive_sigma_y", "witness_sigma_y",
                 "drive_core_emit_x", "witness_core_emit_x", "drive_core_emit_y", "witness_core_emit_y"):
        f = (lambda v: f"{v:.1f}") if name in S.ABS else (lambda v: f"{100 * (np.exp(v) - 1):.0f}%")
        L.append(f"  {label(name):26s} " + "; ".join(f"{t['input'].split(':')[-2] if t['input'].count(':') > 1 else t['input']} {f(t['bmad_rms'])} | {f(t['model_rms'])}"
                                                    for t in res["per_quantity"][name]["top_inputs"]))
    # where the disagreement sits: injector inputs against linac / BC20 inputs, and base point by base point
    inj = np.array([k in rows[0]["injector"] for k in keys])
    shown = ("bunch_spacing", "x_offset", "y_offset", "drive_sigma_z", "drive_sigma_x", "drive_sigma_y", "drive_core_emit_x", "drive_core_emit_y",
             "witness_sigma_z", "witness_sigma_x", "witness_sigma_y", "witness_core_emit_x", "witness_core_emit_y")

    def agree(B, M, s):
        ok = np.isfinite(B) & np.isfinite(M); sig = ok & (np.abs(B) > 3 * s)
        return {"n_significant": int(sig.sum()), "sign_agreement": float(np.mean(np.sign(B[sig]) == np.sign(M[sig]))) if sig.any() else None,
                "slope": float(np.sum(B[ok] * M[ok]) / np.sum(B[ok] ** 2)), "r": float(np.corrcoef(B[ok], M[ok])[0, 1])}

    def cell(g):
        return f"{g['n_significant']:3d} " + (f"{100 * g['sign_agreement']:4.0f}%" if g["sign_agreement"] is not None else "    -") + f" {g['slope']:5.2f} {g['r']:5.2f}"
    res["by_input_group"], res["by_base_point"] = {}, {}
    L += ["", f"by input group (significant changes, sign ok, slope, r): the {int(inj.sum())} injector inputs | the {int((~inj).sum())} linac and BC20 inputs",
          f"  {'':26s} {'injector':>21s}   {'linac and BC20':>21s}"]
    for name in shown:
        q = KEYS.index(name)
        gi, gl = agree(dB[:, inj, q], dM[:, inj, q], sigma[q]), agree(dB[:, ~inj, q], dM[:, ~inj, q], sigma[q])
        res["by_input_group"][name] = {"injector": gi, "linac_bc20": gl}
        L.append(f"  {label(name):26s} {cell(gi)}   {cell(gl)}")
    L += ["", "by base point (slope, r over the 35 inputs):", f"  {'':26s} " + " ".join(f"{b[-12:]:>12s}" for b in bases)]
    for name in shown:
        q = KEYS.index(name)
        gb = [agree(dB[i, :, q], dM[i, :, q], sigma[q]) for i in range(nb)]
        res["by_base_point"][name] = dict(zip(bases, gb))
        L.append(f"  {label(name):26s} " + " ".join(f"{g['slope']:5.2f} {g['r']:5.2f} " for g in gb))
    L += ["", "base points, model against Bmad at the base row (spacing um, x offset um, drive / witness x size ratio model / Bmad):"]
    for i, b in enumerate(bases):
        c = by[(b, None, 0)]
        if c in bm:
            e = md[c] - bm[c]["full"]
            res["base_points"][b] = dict(zip(KEYS, e.tolist()))
            L.append(f"  {b:26s} spacing {e[KEYS.index('bunch_spacing')]:+6.1f}  x offset {e[KEYS.index('x_offset')]:+7.0f}  x size {np.exp(e[KEYS.index('drive_sigma_x')]):.2f} / {np.exp(e[KEYS.index('witness_sigma_x')]):.2f}"
                     f"  ({bm[c]['n']} particles per bunch)")
    out = XG / "results/stageG/gradcheck"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}_{a.tag}.json").write_text(json.dumps(res, indent=1)); (out / f"{a.name}_{a.tag}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
