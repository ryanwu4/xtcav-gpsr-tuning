"""Figures for the beam-latent test (Ryan 11-24): the 6D phase-space error of a flow with the beam latent beside one
without it, on the held-out rows of scripts/stageG_latent_test_score.py.

  CUDA_VISIBLE_DEVICES=0 python scripts/stageG_latent_test_figure.py --with-latent with2abc_tw512 --without with2abc_tw512_nolatent \
      --labels "With latent, 74k steps" "Without latent, 74k steps" --name latent_vs_none_74k
-> results/stageG/latent_test/figures/<name>_radius.png   per-beam 6D radius and the share of particles outside a radius
   results/stageG/latent_test/figures/<name>_paired.png   the same beams, with against without
   results/stageG/latent_test/figure_cache/<tag>.npz      per-row numbers (reused on the next call)

The error measure is the report card's: each simulated beam is pulled back through the flow to its base space, where
a perfect flow gives a unit 6D Gaussian. Radius = distance from the origin there. For a perfect flow 95 % of the
particles lie inside 3.55. "With latent" uses the latent predicted from the knobs (as in use); the dashed line is the
same flow with the latent inferred from the simulated beam itself (not available in use).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from scipy.stats import chi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("score", HERE / "stageG_latent_test_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
OUT = S.XG / "results/stageG/latent_test"
EDGES = np.linspace(0, 20, 401)
BLUE, ORANGE, INK, INK2, MUTED, GRID, AXIS, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def radii(flow, xs, kn, b, s):
    h = flow._cond_h(flow._encode(kn, b), b, s)
    mu, L = flow._whiten(h, b)
    w = torch.linalg.solve_triangular(L, (xs - mu.unsqueeze(1)).transpose(1, 2), upper=False).transpose(1, 2)
    m, n, _ = xs.shape
    z, _ = flow._inverse_enc(w.reshape(m * n, 6), h.unsqueeze(1).expand(m, n, -1).reshape(m * n, -1))
    return z.reshape(m, n, 6).norm(dim=-1)


@torch.no_grad()
def collect(tag, n_rows=480):
    cache = OUT / "figure_cache" / f"{tag}.npz"
    if cache.exists():
        return dict(np.load(cache))
    dev = "cuda"
    flow = S.load_flow(str(S.TB / f"trained/energyfb_stage1_mfff_{tag}_{S.D}/checkpoints/final_ema.ckpt"), map_location=dev).to(dev).eval()
    latent = bool(flow.hparams.get("beam_latent_dim", 0))
    keys = json.loads(Path(str(S.TABLE)[:-3] + "_norm.json").read_text())["knob_keys"]
    col = [keys.index(k) for k in flow.hparams.knob_keys]
    lo, hi = flow.knob_low.double().cpu().numpy(), flow.knob_high.double().cpu().numpy()
    res = {f"{k}_{b}": [] for k in ("r95", "r95_oracle", "row") for b in (0, 1)}
    hist = {f"{k}_{b}": np.zeros(len(EDGES) - 1) for k in ("hist", "hist_oracle") for b in (0, 1)}
    over = {f"{k}_{b}": 0 for k in ("over", "over_oracle", "n") for b in (0, 1)}
    edges = torch.tensor(EDGES, dtype=torch.float32, device=dev)
    with h5py.File(S.TABLE) as h:
        rows = np.flatnonzero(h["holdout"][...].astype(bool))
        rows = np.sort(np.random.default_rng(0).choice(rows, min(n_rows, len(rows)), replace=False))
        knobs = (h["knobs"][...][rows].astype(np.float64)[:, col] - lo) / np.maximum(hi - lo, 1e-12)
        for i0 in range(0, len(rows), 16):
            r = rows[i0:i0 + 16]
            kn = torch.tensor(knobs[i0:i0 + 16], dtype=torch.float32, device=dev)
            for b, name in enumerate(("drive", "witness")):
                ok = torch.tensor(h[f"{name}_density"][...][r].astype(bool), device=dev)
                x = torch.tensor(h[f"{name}_parts"][r[0]:r[-1] + 1][r - r[0]], dtype=torch.float64, device=dev)
                mean, std = flow._scaler(b)
                xs = ((x - mean.double()) / std.double()).float()
                cases = [("", flow.latent_prior_params(kn, b)[0] if latent else None)]
                if latent:
                    cases.append(("_oracle", flow.latent_posterior_params(xs, kn, b, flow._encode(kn, b))[0]))
                for suf, s in cases:
                    rad = radii(flow, xs, kn, b, s)[ok]
                    res[f"r95{suf}_{b}"] += list(torch.quantile(rad, 0.95, dim=1).cpu().numpy())
                    hist[f"hist{suf}_{b}"] += torch.histogram(rad.flatten().cpu(), edges.cpu())[0].numpy()
                    over[f"over{suf}_{b}"] += int((rad > EDGES[-1]).sum())
                res[f"row_{b}"] += list(r[ok.cpu().numpy()])
                over[f"n_{b}"] += int(ok.sum()) * x.shape[1]
    out = {k: np.array(v) for k, v in {**res, **hist, **over}.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def outside(d, key, b):
    """Share of the particles outside each radius of EDGES[1:]."""
    n = d[f"n_{b}"]
    inside = np.cumsum(d[f"{key}_{b}"])
    return 1 - inside / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-latent", required=True)
    ap.add_argument("--without", required=True)
    ap.add_argument("--labels", nargs=2, default=["With latent", "Without latent"])
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    W, N = collect(a.with_latent), collect(a.without)
    lw_, ln_ = a.labels
    lo_ = "With latent, inferred from the beam\n(not available in use)"
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), facecolor=SURFACE)
    bins = np.linspace(3.0, 9.0, 61)
    for b, name in enumerate(("Drive bunch", "Witness bunch")):
        ax = axes[0, b]
        style(ax)
        ax.hist(np.clip(W[f"r95_{b}"], None, bins[-1]), bins, color=BLUE, alpha=0.55, lw=0, label=lw_)
        ax.hist(np.clip(N[f"r95_{b}"], None, bins[-1]), bins, color=ORANGE, alpha=0.6, lw=0, label=ln_)
        ax.hist(np.clip(W[f"r95_oracle_{b}"], None, bins[-1]), bins, histtype="step", color=INK2, lw=1.2, ls="--", label=lo_)
        ax.axvline(3.55, color=MUTED, lw=1.2, label="Perfect flow (3.55)")
        top = ax.get_ylim()[1]
        for d, c, y in ((W, BLUE, 0.48), (N, ORANGE, 0.80)):
            m = np.median(d[f"r95_{b}"])
            ax.annotate(f"median {m:.2f}", (m, top * y), color=INK, fontsize=9.5, ha="left", xytext=(6, 0), textcoords="offset points")
            ax.plot([m, m], [0, top * y], color=c, lw=1.6)
        ax.set_ylim(0, top)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_title(name, color=INK, fontsize=12, loc="left")
        ax.set_xlabel("6D radius holding 95 % of a beam's particles (9 and above in the last bin)", color=INK2, fontsize=9.5)
        if b == 0:
            ax.set_ylabel("held-out beams", color=INK2, fontsize=10)
            ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
        ax = axes[1, b]
        style(ax)
        r = EDGES[1:]
        ax.plot(r, chi.sf(r, 6), color=MUTED, lw=1.2, label="Perfect flow")
        ax.plot(r, outside(W, "hist_oracle", b), color=INK2, lw=1.2, ls="--", label=lo_)
        ax.plot(r, outside(W, "hist", b), color=BLUE, lw=2, label=lw_)
        ax.plot(r, outside(N, "hist", b), color=ORANGE, lw=2, label=ln_)
        ax.axhline(0.05, color=AXIS, lw=0.8)
        ax.text(11.9, 0.043, "5 % of the particles", color=INK2, fontsize=8.5, ha="right", va="top")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1)
        ax.set_xlim(2, 12)
        ax.set_xlabel("6D radius in the flow's base space", color=INK2, fontsize=9.5)
        if b == 0:
            ax.set_ylabel("share of simulated particles outside the radius", color=INK2, fontsize=10)
            ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    n = len(W["r95_0"])
    fig.suptitle(f"6D phase-space error with and without the beam latent ({n} held-out beams)", color=INK, fontsize=13.5, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    p1 = OUT / "figures" / f"{a.name}_radius.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor=SURFACE)
    for b, name in enumerate(("Drive bunch", "Witness bunch")):
        ax = axes[b]
        style(ax)
        common, iw, in_ = np.intersect1d(W[f"row_{b}"], N[f"row_{b}"], return_indices=True)
        x, y = W[f"r95_{b}"][iw], N[f"r95_{b}"][in_]
        lim = (3.2, 9.0)
        ax.plot(lim, lim, color=AXIS, lw=1)
        ax.scatter(np.clip(x, None, lim[1]), np.clip(y, None, lim[1]), s=14, color=ORANGE, alpha=0.6, lw=0)
        ax.axvline(3.55, color=MUTED, lw=0.8)
        ax.axhline(3.55, color=MUTED, lw=0.8)
        ax.text(7.55, 7.75, "equal", color=INK2, fontsize=8.5, ha="center", va="center", rotation=45)
        ax.text(8.9, 3.62, "perfect flow", color=INK2, fontsize=8.5, ha="right")
        ax.text(0.05, 0.95, f"{np.sum(y < x)} of {len(x)} beams are better\nwithout the latent", transform=ax.transAxes, color=INK, fontsize=9.5, va="top")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(name, color=INK, fontsize=12, loc="left")
        ax.set_xlabel(f"6D radius (95 %), {lw_[0].lower() + lw_[1:]}", color=INK2, fontsize=9.5)
        ax.set_ylabel(f"6D radius (95 %), {ln_[0].lower() + ln_[1:]}", color=INK2, fontsize=9.5)
    fig.suptitle("The same held-out beams in both models (values above 9 drawn at 9)", color=INK, fontsize=12.5, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    p2 = OUT / "figures" / f"{a.name}_paired.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    for b, name in enumerate(("drive", "witness")):
        print(f"{name}: median 6D radius {np.median(W[f'r95_{b}']):.2f} with, {np.median(N[f'r95_{b}']):.2f} without, {np.median(W[f'r95_oracle_{b}']):.2f} inferred latent; "
              f"outside 3.55: {outside(W, 'hist', b)[70]:.3f} / {outside(N, 'hist', b)[70]:.3f} (perfect 0.050); beyond 20: {W[f'over_{b}']}, {N[f'over_{b}']} particles")
    print(p1, p2, sep="\n")


if __name__ == "__main__":
    main()
