"""Beam-latent test (Ryan 11-22): how well one flow describes a simulated beam in 6D from the knobs alone, and how
sharp its sampled beams are. For the runs of scripts/stageG_latent_test_chain.sh and their baselines.

  CUDA_VISIBLE_DEVICES=1 python scripts/stageG_latent_test_score.py --tag with2abc_tw512_long [--ckpt final_ema.ckpt] [--rows 480]
-> results/stageG/latent_test/<tag>.json

Rows: a fixed random subset of the held-out rows of the all-data table (never trained on; the conformal calibration
set is not used here, Ryan 11-22). Per bunch:
  6D radius      each simulated beam is pulled back through the flow to its Gaussian base space; the score is the
                 radius that holds 95 % of its particles (3.55 for a perfect flow; the report card's 6D score,
                 facet2-conformal). "knobs" = beam latent at its knob-only prior mean (a flow without a latent has
                 only this); "oracle" = latent inferred from the simulated beam itself (what the flow could do if
                 the knobs gave the right latent; not a prediction).
  latent miss    distance of the inferred latent from the knob prediction, rms over the latent's dimensions, in
                 prior widths.
  screen scores  facet2_conformal.report_card.screens on 8 sampled beams (latent drawn from the prior, as in use):
                 share of the charge in the wrong pixel of a 32 x 32 (z, energy) image, against the same score for
                 one more surrogate draw (the sampling floor); largest gap in the current profile; slice energy
                 spread of the simulated beam over the sampled one (1 = no blur, below 1 = the model is blurred).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from twobunch_cnf.model import load_flow

sys.path.insert(0, "/home/rwu4/photoinjector-rl/facet2-conformal")
from facet2_conformal.report_card import screens  # noqa: E402

XG = Path(__file__).resolve().parents[1]
TB = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl")
TABLE = TB / "processed/energyfb_stage1_2abc_mfff_P4096_2026-11-14.h5"
D = "2026-11-11"
K = 8


def radius95(flow, xs, kn, b, s):
    h = flow._cond_h(flow._encode(kn, b), b, s)
    mu, L = flow._whiten(h, b)
    w = torch.linalg.solve_triangular(L, (xs - mu.unsqueeze(1)).transpose(1, 2), upper=False).transpose(1, 2)
    m, n, _ = xs.shape
    z, _ = flow._inverse_enc(w.reshape(m * n, 6), h.unsqueeze(1).expand(m, n, -1).reshape(m * n, -1))
    return torch.quantile(z.reshape(m, n, 6).norm(dim=-1), 0.95, dim=1).cpu().numpy()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="final_ema.ckpt", help="file in the run's checkpoints/, or a path")
    ap.add_argument("--rows", type=int, default=480)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ckpt = Path(a.ckpt) if "/" in a.ckpt else TB / f"trained/energyfb_stage1_mfff_{a.tag}_{D}/checkpoints" / a.ckpt
    dev = "cuda"
    flow = load_flow(str(ckpt), map_location=dev).to(dev).eval()
    latent = bool(flow.hparams.get("beam_latent_dim", 0))
    keys = json.loads(Path(str(TABLE)[:-3] + "_norm.json").read_text())["knob_keys"]
    col = [keys.index(k) for k in flow.hparams.knob_keys]
    lo, hi = flow.knob_low.double().cpu().numpy(), flow.knob_high.double().cpu().numpy()
    g = torch.Generator(device=dev).manual_seed(0)
    res = {b: {k: [] for k in ("r_knobs", "r_oracle", "miss", "img", "img_floor", "profile", "slice")} for b in (0, 1)}
    with h5py.File(TABLE) as h:
        rows = np.flatnonzero(h["holdout"][...].astype(bool))
        rows = np.sort(np.random.default_rng(0).choice(rows, min(a.rows, len(rows)), replace=False))
        knobs = (h["knobs"][...][rows].astype(np.float64)[:, col] - lo) / np.maximum(hi - lo, 1e-12)
        for i0 in range(0, len(rows), 16):
            r = rows[i0:i0 + 16]
            kn = torch.tensor(knobs[i0:i0 + 16], dtype=torch.float32, device=dev)
            for b, name in enumerate(("drive", "witness")):
                ok = h[f"{name}_density"][...][r].astype(bool)
                x = torch.tensor(h[f"{name}_parts"][r[0]:r[-1] + 1][r - r[0]], dtype=torch.float64, device=dev)
                mean, std = flow._scaler(b)
                xs = ((x - mean.double()) / std.double()).float()
                if latent:
                    mp, lp = flow.latent_prior_params(kn, b)
                    mq, _ = flow.latent_posterior_params(xs, kn, b, flow._encode(kn, b))
                    res[b]["r_knobs"] += list(radius95(flow, xs, kn, b, mp)[ok])
                    res[b]["r_oracle"] += list(radius95(flow, xs, kn, b, mq)[ok])
                    res[b]["miss"] += list(torch.sqrt(((mq - mp) ** 2 / torch.exp(lp)).mean(-1)).cpu().numpy()[ok])
                else:
                    res[b]["r_knobs"] += list(radius95(flow, xs, kn, b, None)[ok])
                d = flow.sample_bunch(kn.repeat_interleave(K, dim=0), b, x.shape[1], generator=g).double().cpu().numpy()
                d = d.reshape(len(r), K, x.shape[1], 6)
                xt = x.cpu().numpy()
                for i in np.flatnonzero(ok):
                    sc = screens.screen_scores(xt[i], d[i], resolutions=(32,))
                    res[b]["img"].append(sc["img32"][0])
                    res[b]["img_floor"].append(sc["img32"][1])
                    res[b]["profile"].append(sc["profile"][0])
                    res[b]["slice"].append(sc["slice_ratio"])
    out = {"tag": a.tag, "ckpt": str(ckpt), "table": str(TABLE), "n_rows": int(len(rows)), "beam_latent_dim": int(flow.hparams.get("beam_latent_dim", 0)),
           "beam_latent_beta": float(flow.hparams.get("beam_latent_beta", 1.0)), "k_draws": K}
    q = lambda v, p: float(np.nanquantile(np.array(v, float), p)) if len(v) else None
    for b, name in enumerate(("drive", "witness")):
        r = res[b]
        out[name] = {"n": len(r["r_knobs"]),
                     "radius_knobs": {"median": q(r["r_knobs"], 0.5), "p90": q(r["r_knobs"], 0.9)},
                     "radius_oracle": {"median": q(r["r_oracle"], 0.5), "p90": q(r["r_oracle"], 0.9)},
                     "latent_miss": {"median": q(r["miss"], 0.5), "p90": q(r["miss"], 0.9)},
                     "lps_image_32": {"median": q(r["img"], 0.5), "p90": q(r["img"], 0.9), "floor_median": q(r["img_floor"], 0.5)},
                     "current_profile_gap": {"median": q(r["profile"], 0.5), "p90": q(r["profile"], 0.9)},
                     "slice_spread_ratio": {"p10": q(r["slice"], 0.1), "median": q(r["slice"], 0.5), "p90": q(r["slice"], 0.9)}}
    dst = Path(a.out) if a.out else XG / "results/stageG/latent_test" / f"{a.tag}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    f = lambda v: "  -  " if v is None else f"{v:5.2f}"
    for name in ("drive", "witness"):
        o = out[name]
        print(f"{a.tag} [{name}, n {o['n']}] 6D radius from the knobs {f(o['radius_knobs']['median'])} (90 % {f(o['radius_knobs']['p90'])}), oracle latent "
              f"{f(o['radius_oracle']['median'])} | LPS image {f(o['lps_image_32']['median'])} (floor {f(o['lps_image_32']['floor_median'])}) | "
              f"slice spread ratio {f(o['slice_spread_ratio']['median'])}")


if __name__ == "__main__":
    main()
