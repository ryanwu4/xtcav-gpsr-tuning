"""Image-level error of a stage-1 surrogate on the 237 E331 prior-state scan steps (scaling study, Ryan 11-11):
the surrogate's beam and Bmad's beam of the same step rendered through the same XTCAV image path, compared as images.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src python scripts/stageG_stage1_surrogate_images.py --tag full [--ckpt final_ema.ckpt] [--limit 8]
-> results/stageG/stage1/surrogate/<tag>_images.json

The image path is the E331 fit model of the probe's fit (data/s2e_efb5_E331_prior/probe.json: reset state, nominal
streak), used only as a renderer (stageF_score_bmad_probe.build / render / bmad_beam): Bmad's XTCAVF beam goes in as
in that script; the new surrogate's MFFF clouds (sampled at the step's 35 inputs, beam latent at its prior mean)
take the fit model's own route (FF stretch, re-centre, back-drift). Each bunch carries Bmad's bunch charge, so the
image error measures position and shape, not the charge prediction. Per step: TV distance between the two unit-sum
images (0 identical, 2 disjoint), energy-gated separation and image x rms of each, whole image and per energy band.
Every 10th step also gets the TV between two independent surrogate draws (the sampling floor).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402
import stageF_score_bmad_probe as S  # noqa: E402
from stageE_fit_diag import band_xrms  # noqa: E402
from twobunch_cnf.model import load_flow  # noqa: E402
from xtcav_gpsr_tuning.convert import cloud_to_beam  # noqa: E402
from xtcav_gpsr_tuning.segment import back_drift  # noqa: E402

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
D = "2026-11-11"
PROBE = XG / "data" / "s2e_efb5_E331_prior"
TABLE = TB / f"processed/efb5_E331_prior_mfff_P4096_{D}"
N = 16384


@torch.no_grad()
def surrogate_beam(m, flow, k, q_drive, q_witness, seed):
    """The new flow's two bunches at normalized inputs k (1, 35) as the fit model's beam at the XTCAVF entrance."""
    import cheetah
    from xtcav_segment.mfff import ff_segment
    g = torch.Generator(device=k.device).manual_seed(seed)
    dr, wi = (flow.sample_bunch(k, j, N, generator=g, s=flow.latent_prior_params(k, j)[0]).double() for j in (0, 1))
    qd = torch.full((1, N), q_drive / N, dtype=torch.float64, device=k.device)
    qw = torch.full((1, N), q_witness / N, dtype=torch.float64, device=k.device)
    beam = cloud_to_beam(torch.cat([dr, wi], dim=1), m.E_ref, torch.cat([qd, qw], dim=1), device=k.device)
    beam = ff_segment(m.ff_spec, dict(zip(m.ff_keys, m.ff_values())), +1, device=k.device).track(beam)
    p, qc = beam.particles, beam.particle_charges
    tau = p[..., 4] - (p[..., 4] * qc).sum(-1, keepdim=True) / qc.sum(-1, keepdim=True)
    beam = cheetah.ParticleBeam(particles=torch.cat([p[..., :4], tau.unsqueeze(-1), p[..., 5:]], dim=-1), energy=beam.energy,
                                particle_charges=qc, survival_probabilities=beam.survival_probabilities, s=beam.s, species=beam.species)
    return back_drift(beam, m.handoff_back_drift_m), qd, qw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="final_ema.ckpt")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only every (237 // limit)-th step (test)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = TB / f"trained/energyfb_stage1_mfff_{a.tag}_{D}"
    if a.ckpt == "best":                                       # the saved checkpoint with the lowest validation metric
        ckpt = min((run / "checkpoints").glob("best-*.ckpt"), key=lambda q: float(q.stem.rsplit("=", 1)[1]))
    else:
        ckpt = Path(a.ckpt) if "/" in a.ckpt else run / "checkpoints" / a.ckpt
    flow = load_flow(str(ckpt), map_location=dev).to(dev).eval()
    norm = json.loads(Path(str(TABLE) + "_norm.json").read_text())
    lo, hi = np.array(norm["knob_low"]), np.array(norm["knob_high"])
    with h5py.File(str(TABLE) + ".h5") as h:
        kn = {int(i): (k - lo) / (hi - lo) for i, k in zip(h["idx"][...], h["knobs"][...].astype(np.float64))}
    probe = json.loads((PROBE / "probe.json").read_text())
    (tag, pt), = probe["points"].items()
    m, t, pos, _ = S.build(pt["fit"], pt["state"], dev)
    if getattr(m, "veff_frac", None) is not None:
        with torch.no_grad():
            m.veff_frac.zero_()                                   # nominal streak
    rows = probe["rows"][:: max(1, len(probe["rows"]) // a.limit)] if a.limit else probe["rows"]
    recs = []
    for j, r in enumerate(rows):
        i = pos[(r["run"], r["step"])]
        s = 0 if float(t["images"][0, i].sum()) > 0 else 1
        real = t["images"][s, i]
        bb, qd, qw, sp_b = S.bmad_beam(m, PROBE / f"sample_{r['idx']:05d}_XTCAVF.h5")
        bi, _, bs = S.render(m, bb, qd, qw, i)
        k = torch.as_tensor(kn[r["idx"]], dtype=torch.float32, device=dev).unsqueeze(0)
        sb, sqd, sqw = surrogate_beam(m, flow, k, float(qd.sum()), float(qw.sum()), 0)
        ci, _, cs = S.render(m, sb, sqd, sqw, i)
        bi, ci = bi[s, 0], ci[s, 0]
        rec = {**r, "tv_sur_bmad": float((ci - bi).abs().sum()), "tv_sur_real": float((ci - real).abs().sum()), "tv_bmad_real": float((bi - real).abs().sum()),
               "sep_sur": float(cs[s, 0]), "sep_bmad": float(bs[s, 0]), "xrms_sur": float(S.xrms(ci)), "xrms_bmad": float(S.xrms(bi)),
               "band_xrms_sur": band_xrms(ci.cpu()), "band_xrms_bmad": band_xrms(bi.cpu())}
        if j % 10 == 0:
            sb2, _, _ = surrogate_beam(m, flow, k, float(qd.sum()), float(qw.sum()), 1)
            c2, _, _ = S.render(m, sb2, sqd, sqw, i)
            rec["tv_floor"] = float((c2[s, 0] - ci).abs().sum())
        recs.append(rec)
    med = lambda f: float(np.nanmedian([f(x) for x in recs]))
    summ = {"n": len(recs), "tv_sur_bmad": med(lambda x: x["tv_sur_bmad"]), "tv_sur_real": med(lambda x: x["tv_sur_real"]), "tv_bmad_real": med(lambda x: x["tv_bmad_real"]),
            "tv_floor": float(np.median([x["tv_floor"] for x in recs if "tv_floor" in x])),
            "sep_err_um_rms": float(np.sqrt(np.mean([(x["sep_sur"] - x["sep_bmad"]) ** 2 for x in recs]))),
            "xrms_sur_over_bmad": med(lambda x: x["xrms_sur"] / x["xrms_bmad"]),
            "band_xrms_sur_over_bmad": [med(lambda x, b=b: x["band_xrms_sur"][b] / x["band_xrms_bmad"][b]) for b in (0, 1)]}
    out = XG / "results" / "stageG" / "stage1" / "surrogate"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.out_tag or a.tag}_images.json").write_text(json.dumps({"tag": a.tag, "ckpt": str(ckpt), "n_sample": N, "summary": summ, "rows": recs}, indent=1))
    print(a.tag, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}))


if __name__ == "__main__":
    main()
