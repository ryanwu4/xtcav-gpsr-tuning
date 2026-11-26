"""Phase-space pictures for the beam-latent test (Ryan 11-24): simulated held-out beams beside the beams a flow with the
latent and a flow without it draw for the same settings. Runs on the CPU (a few beams only).

  PYTHONPATH=$PWD/src python scripts/stageG_latent_test_corner.py --with-latent with2abc_tw512_long \
      --without with2abc_tw512_long_nolatent --labels "With latent (incumbent)" "Without latent (new)" --name latent_vs_none_148k
-> results/stageG/latent_test/figures/<name>_corner_{drive,witness}.png   6D corner plot of one typical held-out beam
   results/stageG/latent_test/figures/<name>_lps.png                      z-energy of four held-out beams, both bunches

"With latent" is drawn as the model is used: the latent at the mean the knobs predict. The typical beam is the one
whose 6D radius in the with-latent flow is closest to the median for both bunches; the four beams of the second figure
sit at the 10 / 40 / 60 / 90 % points of that radius. Needs the caches of stageG_latent_test_figure.py for both tags.
Filled grey = Bmad (inner 50 %, outer 90 % of the particles); lines = the 90 % contour of each model.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("score", HERE / "stageG_latent_test_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
OUT = S.XG / "results/stageG/latent_test"
BLUE, ORANGE, INK, INK2, MUTED, GRID, AXIS, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
GREY50, GREY90 = "#9c9a93", "#d6d5cd"
NAMES = ["z (µm)", "energy (MeV)", "x (µm)", "x′ (µrad)", "y (µm)", "y′ (µrad)"]
N_DRAW = 40000


def display(p):
    """(n, 6) x, y, z, px, py, pz [m, eV/c] -> z, energy, x, x', y, y' [um, MeV, um, urad, um, urad]; energy is pz."""
    x, y, z, px, py, pz = p.T
    return np.stack([1e6 * z, 1e-6 * pz, 1e6 * x, 1e6 * px / pz, 1e6 * y, 1e6 * py / pz], axis=1)


def flow_of(tag):
    return S.load_flow(str(S.TB / f"trained/energyfb_stage1_mfff_{tag}_{S.D}/checkpoints/final_ema.ckpt"), map_location="cpu").eval()


@torch.no_grad()
def draws(flow, knobs_raw, b, seed=0):
    keys = json.loads(Path(str(S.TABLE)[:-3] + "_norm.json").read_text())["knob_keys"]
    col = [keys.index(k) for k in flow.hparams.knob_keys]
    lo, hi = flow.knob_low.double().numpy(), flow.knob_high.double().numpy()
    kn = torch.tensor((knobs_raw.astype(np.float64)[:, col] - lo) / np.maximum(hi - lo, 1e-12), dtype=torch.float32)
    s = flow.latent_prior_params(kn, b)[0] if flow.hparams.get("beam_latent_dim", 0) else None
    g = torch.Generator().manual_seed(seed)
    return flow.sample_bunch(kn, b, N_DRAW, generator=g, s=s).double().numpy()


def level(hist, mass):
    """Density level whose super-level set holds `mass` of the histogram."""
    v = np.sort(hist.ravel())[::-1]
    c = np.cumsum(v)
    return v[min(np.searchsorted(c, mass * c[-1]), len(v) - 1)]


def density(a, b, ra, rb, bins=56, smooth=1.3):
    h = np.histogram2d(a, b, bins=bins, range=[ra, rb])[0].T
    return gaussian_filter(h, smooth)


def panel2d(ax, sim, models, i, j, rng, fill=True):
    xc = np.linspace(*rng[i], 56 + 1)
    yc = np.linspace(*rng[j], 56 + 1)
    X, Y = 0.5 * (xc[1:] + xc[:-1]), 0.5 * (yc[1:] + yc[:-1])
    h = density(sim[:, i], sim[:, j], rng[i], rng[j])
    ax.contourf(X, Y, h, levels=[level(h, 0.9), level(h, 0.5), h.max() * 1.01], colors=[GREY90, GREY50])
    for m, c in zip(models, (BLUE, ORANGE)):
        hm = density(m[:, i], m[:, j], rng[i], rng[j])
        ax.contour(X, Y, hm, levels=[level(hm, 0.9)], colors=[c], linewidths=1.6)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)


def ranges(sim, models):
    """Axis ranges: the simulated beam's 0.5-99.5 % span, widened to hold the models' 2-98 % span, plus a margin."""
    out = []
    for i in range(6):
        lo, hi = np.percentile(sim[:, i], [0.5, 99.5])
        for m in models:
            a, b = np.percentile(m[:, i], [2, 98])
            lo, hi = min(lo, a), max(hi, b)
        pad = 0.12 * (hi - lo)
        out.append((lo - pad, hi + pad))
    return out


def legend_handles(labels):
    return [Patch(facecolor=GREY50, edgecolor="none", label="Bmad, inner 50 % of the particles"), Patch(facecolor=GREY90, edgecolor="none", label="Bmad, 90 %"),
            Line2D([], [], color=BLUE, lw=2, label=f"{labels[0]}, 90 % contour"), Line2D([], [], color=ORANGE, lw=2, label=f"{labels[1]}, 90 % contour")]


def corner(sim, models, labels, title, note, path):
    rng = ranges(sim, models)
    fig, axes = plt.subplots(6, 6, figsize=(13.5, 13.5), facecolor=SURFACE)
    for j in range(6):
        for i in range(6):
            ax = axes[j, i]
            if i > j:
                ax.axis("off")
                continue
            style(ax)
            if i == j:
                edges = np.linspace(*rng[i], 61)
                ax.hist(sim[:, i], bins=edges, density=True, color=GREY90, edgecolor="none")
                for m, c in zip(models, (BLUE, ORANGE)):
                    ax.hist(m[:, i], bins=edges, density=True, histtype="step", color=c, lw=1.6)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:
                panel2d(ax, sim, models, i, j, rng)
                ax.set_ylim(*rng[j])
            ax.set_xlim(*rng[i])
            if j == 5:
                ax.set_xlabel(NAMES[i], color=INK2, fontsize=10)
            else:
                ax.set_xticklabels([])
            if i == 0 and j > 0:
                ax.set_ylabel(NAMES[j], color=INK2, fontsize=10)
            elif i != j:
                ax.set_yticklabels([])
    fig.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=15, color=INK)
    fig.text(0.06, 0.948, note, ha="left", va="top", fontsize=10.5, color=INK2)
    fig.legend(handles=legend_handles(labels), loc="upper right", bbox_to_anchor=(0.95, 0.9), frameon=False, fontsize=11, labelcolor=INK2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.06, top=0.92, wspace=0.08, hspace=0.08)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(path)


def lps(beams, labels, path):
    """beams: list of dicts {sim: [drive, witness], models: [[drive, witness], [drive, witness]], r: text}."""
    n = len(beams)
    fig, axes = plt.subplots(2, n, figsize=(4.1 * n, 8.2), facecolor=SURFACE)
    for k, bm in enumerate(beams):
        for b, bunch in enumerate(("Drive", "Witness")):
            ax = axes[b, k]
            style(ax)
            sim, models = bm["sim"][b], [m[b] for m in bm["models"]]
            rng = ranges(sim, models)
            panel2d(ax, sim, models, 0, 1, rng)
            ax.set_xlim(*rng[0])
            ax.set_ylim(*rng[1])
            ax.set_title(f"{bunch} bunch, beam {k + 1}\n{bm['r'][b]}", loc="left", fontsize=10, color=INK)
            if b == 1:
                ax.set_xlabel(NAMES[0], color=INK2, fontsize=10)
            if k == 0:
                ax.set_ylabel(NAMES[1], color=INK2, fontsize=10)
    fig.suptitle("Longitudinal phase space of four held-out beams: Bmad against the two surrogates", x=0.04, y=0.985, ha="left", fontsize=14, color=INK)
    fig.legend(handles=legend_handles(labels), loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4, frameon=False, fontsize=10, labelcolor=INK2)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.07, top=0.84, wspace=0.22, hspace=0.3)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-latent", required=True)
    ap.add_argument("--without", required=True)
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    A, B = dict(np.load(OUT / "figure_cache" / f"{a.with_latent}.npz")), dict(np.load(OUT / "figure_cache" / f"{a.without}.npz"))
    rows = np.intersect1d(A["row_0"], A["row_1"])
    pick = lambda C, b: C[f"r95_{b}"][np.searchsorted(C[f"row_{b}"], rows)]
    ra = [pick(A, 0), pick(A, 1)]
    rb = [pick(B, 0), pick(B, 1)]
    typical = rows[np.argmin(np.abs(ra[0] - np.median(ra[0])) / ra[0].std() + np.abs(ra[1] - np.median(ra[1])) / ra[1].std())]
    order = np.argsort(ra[0] + ra[1])
    four = [rows[order[int(q * (len(rows) - 1))]] for q in (0.1, 0.4, 0.6, 0.9)]
    flows = [flow_of(a.with_latent), flow_of(a.without)]
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    def beam(row):
        with h5py.File(S.TABLE) as h:
            kn = h["knobs"][row][None]
            sim = [display(h[f"{nm}_parts"][row].astype(np.float64)) for nm in ("drive", "witness")]
        models = [[display(draws(f, kn, b)[0]) for b in (0, 1)] for f in flows]
        i = int(np.flatnonzero(rows == row)[0])
        r = [f"6D radius {ra[b][i]:.2f} with, {rb[b][i]:.2f} without" for b in (0, 1)]
        return {"sim": sim, "models": models, "r": r, "row": int(row)}

    t = beam(typical)
    for b, bunch in enumerate(("drive", "witness")):
        corner(t["sim"][b], [m[b] for m in t["models"]], a.labels,
               f"One typical held-out beam, {bunch} bunch: Bmad against the two surrogates",
               f"{t['r'][b]} the latent (perfect 3.55). Diagonal: grey = Bmad, lines = the models.",
               figs / f"{a.name}_corner_{bunch}.png")
    beams = [beam(r) for r in four]
    lps(beams, a.labels, figs / f"{a.name}_lps.png")
    print("typical row", int(typical), "| four rows", [int(r) for r in four])


if __name__ == "__main__":
    main()
