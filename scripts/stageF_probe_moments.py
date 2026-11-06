"""Stage F: surrogate vs Bmad bunch moments at an S2E probe's exact knobs (stageF_make_bmad_probe.py), for any
surrogate. Each row's physical knobs (the manifest's injector + linac dicts) are mapped into the model's own [0, 1]
frame, the flow is sampled with the beam latent at its prior mean (as the fits' latent_mode "mean") and a fixed base
draw, and drive / witness z widths (RMS, (q84 - q16) / 2, 90 % core RMS) and the centroid spacing are compared with
the row's saved Bmad XTCAVF beam (drive = the heavier weight tag). No image rendering, so no fit state is needed.

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src python scripts/stageF_probe_moments.py s2e_probe_E331_fc --model cnf_f_ctrl
-> data/<probe>/moments_<model>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_stageD2_reach import get_setup  # noqa: E402
from xtcav_gpsr_tuning.s2e_probe import load_s2e_cloud  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
STATS = ("rms", "robust", "core90")


def widths(z, w):
    """[RMS, (q84 - q16) / 2, RMS of the central 90 %] of z with weights w, um."""
    o = np.argsort(z)
    z, w = z[o], w[o] / w.sum()
    c = np.cumsum(w)
    rms = np.sqrt(np.sum(w * (z - np.sum(w * z)) ** 2))
    core = (c > 0.05) & (c < 0.95)
    zc, wc = z[core], w[core] / w[core].sum()
    crms = np.sqrt(np.sum(wc * (zc - np.sum(wc * zc)) ** 2))
    return [1e6 * rms, 1e6 * (np.interp(0.84, c, z) - np.interp(0.16, c, z)) / 2, 1e6 * crms]


def centroid(z, w):
    return float(np.sum(w * z) / np.sum(w))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--model", required=True, help="cnf_f_ctrl (c_b3w2f_ema), cnf_f (c_f_ema), ...")
    ap.add_argument("--n", type=int, default=16384, help="surrogate particles per bunch")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    manifest = {r["idx"]: r for r in json.loads((pdir / "manifest.json").read_text())}
    _, setup, _ = get_setup(a.model, a.device)
    fl, norm = setup.flow, setup.norm
    keys = list(norm["knob_keys"])
    lo, hi = np.asarray(norm["knob_low"], float), np.asarray(norm["knob_high"], float)
    g = torch.Generator().manual_seed(0)                  # as ForwardModel's zd / zw at seed 0
    zb = [torch.randn(a.n, fl.latent_dim, generator=g).to(a.device) for _ in (0, 1)]
    rows = []
    for q in probe["rows"]:
        r = manifest[q["idx"]]
        phys = {**r["injector"], **r["knobs"]}
        missing = [k for k in keys if k not in phys]
        assert not missing, f"model knobs not in the probe manifest: {missing}"
        u = (np.array([phys[k] for k in keys]) - lo) / (hi - lo)
        k = torch.as_tensor(u, dtype=torch.float32, device=a.device)[None]
        cn = [fl.sample_bunch(k, j, a.n, z=zb[j].to(k), s=fl.latent_prior_params(k, j)[0]).double()[0].cpu().numpy()
              for j in (0, 1)]
        cl, w, nd = load_s2e_cloud(pdir / f"sample_{q['idx']:05d}_XTCAVF.h5")
        one = np.ones(a.n)
        rows.append({**q, "u_min": float(u.min()), "u_max": float(u.max()),
                     "bmad": {"drive": widths(cl[:nd, 2], w[:nd]), "witness": widths(cl[nd:, 2], w[nd:]),
                              "spacing_um": 1e6 * (centroid(cl[:nd, 2], w[:nd]) - centroid(cl[nd:, 2], w[nd:]))},
                     "cnf": {"drive": widths(cn[0][:, 2], one), "witness": widths(cn[1][:, 2], one),
                             "spacing_um": 1e6 * (centroid(cn[0][:, 2], one) - centroid(cn[1][:, 2], one))}})
    out = {"probe": a.probe, "model": a.model, "n": a.n, "rows": rows, "summary": {}}
    for tag in probe["points"]:
        rr = [r for r in rows if r["point"] == tag]
        s = {f"{b}_{st}_cnf_over_bmad": float(np.median([r["cnf"][b][i] / r["bmad"][b][i] for r in rr]))
             for b in ("drive", "witness") for i, st in enumerate(STATS)}
        s.update({f"{b}_rms_bmad_um": float(np.median([r["bmad"][b][0] for r in rr])) for b in ("drive", "witness")})
        s["spacing_cnf_over_bmad"] = float(np.median([r["cnf"]["spacing_um"] / r["bmad"]["spacing_um"] for r in rr]))
        s["u_outside_0_1"] = int(sum(r["u_min"] < 0 or r["u_max"] > 1 for r in rr))
        s["n"] = len(rr)
        out["summary"][tag] = s
        print(f"{a.model} {tag}:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
    (pdir / f"moments_{a.model}.json").write_text(json.dumps(out, indent=1))
    print(f"-> {pdir / f'moments_{a.model}.json'}")


if __name__ == "__main__":
    main()
