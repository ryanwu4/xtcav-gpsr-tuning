"""Figures of several fits' states for one day: where each fitted input ends from each start, and whether the starts
that end at a higher image loss are further from the best fit. The numbers are scripts/stageG_fit_states.py's table.

  python scripts/stageG_fit_states_figure.py --out results/stageG/figures/starts_E300 --title "E300" \\
      --group "new surrogate, from the prior state" results/stageE/fits/A.json \\
      --group "new surrogate, random restarts" results/stageE/fits/B.json results/stageE/fits/C.json \\
      --group "current surrogate, two starts" results/stageE/fits/D.json results/stageE/fits/E.json [--session E300]
-> <out>_inputs.png   one row per fitted input, x = fitted value minus prior centre in prior widths, one mark per fit;
                      the grey bar spans the fits of the first --range-groups groups (default 2)
   <out>_loss.png     image loss of every fit against the distance of its state from the best fit of the first group
At most three groups (three colours that stay apart for colour-blind readers; the mark shape repeats the group).
--rescale GROUP INPUT FACTOR shows one group's pull of an input in the other groups' prior width (the joint fit holds
E331's launch quads at E300's ten times narrower width).
Reads fit result files only.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOURS, MARKS = ["#2a78d6", "#eb6834", "#1baf7a"], ["o", "D", "s"]
PLAIN = {
    "S1ELkG": "S1EL strength", "S2ELkG": "S2EL strength", "S3ELkG": "S3EL strength",
    "S1ER_dkG": "S1ER strength", "S2ER_dkG": "S2ER strength", "S3ER_dkG": "S3ER strength",
    "L0BPhaseSet": "L0B phase", "laser_timing_ps": "laser timing", "GUNF:rf_field_scale": "gun field",
    "GUNF:theta0_deg": "gun phase", "distgen:t_dist:dists:d2:avg_t:value": "delay between the pulses",
    "drive_fraction": "drive fraction", "distgen:total_charge:value": "charge", "L0AF_phase_offset_deg": "L0AF phase",
    "SOL10111:solenoid_field_scale": "solenoid", "distgen:r_dist:sigma_xy:value": "laser spot size",
    "distgen:r_dist:truncation_radius:value": "laser truncation radius", "distgen:start:MTE:value": "MTE",
    "distgen:t_dist:dists:d1:sigma_t:value": "witness pulse length", "distgen:t_dist:dists:d2:sigma_t:value": "drive pulse length",
    "Q19851kG": "launch quad Q19851", "Q19871kG": "launch quad Q19871",
    "BC14EnergyOffset": "BC14 energy setpoint offset", "BC20EnergyOffset": "BC20 energy setpoint offset",
}
ORDER = ["gun field", "gun phase", "laser timing", "delay between the pulses", "charge", "drive fraction", "witness pulse length",
         "drive pulse length", "laser spot size", "laser truncation radius", "MTE", "solenoid", "L0AF phase", "L0B phase",
         "BC14 energy setpoint offset", "BC20 energy setpoint offset", "launch quad Q19851", "launch quad Q19871",
         "S1EL strength", "S2EL strength", "S3EL strength", "S1ER strength", "S2ER strength", "S3ER strength"]


def plain(k):
    if k in PLAIN:
        return PLAIN[k]
    if k.endswith("Offset"):
        return f"{k[:4]} mover {k[5]}"
    return k


def load(path, session):
    d = json.loads(Path(path).read_text())
    ses = session or d["sessions"][0]
    f = min(d["fits"], key=lambda x: x["final_img_loss"])
    return {plain(k): v for k, v in f["pulls"][ses].items()}, f["per_session_img"][ses]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="+", action="append", required=True, metavar=("LABEL", "FIT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--session", default=None)
    ap.add_argument("--range-groups", type=int, default=2)
    ap.add_argument("--rescale", nargs=3, action="append", default=[], metavar=("GROUP", "INPUT", "FACTOR"),
                    help="multiply the pull of INPUT (the fit file's key) in group GROUP (1, 2, ...) by FACTOR: for a fit whose "
                         "prior width of that input differs from the other groups' (FACTOR = its width / theirs)")
    a = ap.parse_args()
    assert len(a.group) <= 3, "at most three groups"
    G = [(g[0], [load(p, a.session) for p in g[1:]]) for g in a.group]
    for g, key, fac in a.rescale:
        for pulls, _ in G[int(g) - 1][1]:
            pulls[plain(key)] *= float(fac)
    names = [n for n in ORDER if n in G[0][1][0][0]] + sorted(n for n in G[0][1][0][0] if n not in ORDER)
    y = {n: i for i, n in enumerate(names[::-1])}
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})

    fig, ax = plt.subplots(figsize=(7.6, 0.27 * len(names) + 1.6), facecolor=SURFACE)
    style(ax)
    for v in (-2, -1, 1, 2):
        ax.axvline(v, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=INK2, lw=0.8, zorder=0)
    span = [p for _, fits in G[:a.range_groups] for p, _ in fits]
    if len(span) >= 2:
        for n in names:
            v = [p[n] for p in span]
            ax.plot([min(v), max(v)], [y[n], y[n]], color="#c9c8c2", lw=5, solid_capstyle="round", zorder=1)
    for j, (label, fits) in enumerate(G):
        for i, (p, _) in enumerate(fits):
            ax.scatter([p[n] for n in names], [y[n] for n in names], s=38, marker=MARKS[j], color=COLOURS[j], edgecolor=SURFACE,
                       linewidth=1.2, zorder=3 + (len(G) - j), label=f"{label} ({len(fits)})" if i == 0 and len(fits) > 1 else label if i == 0 else None)
    ax.set_yticks(list(y.values()), list(y.keys()))
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("fitted value minus prior centre, in prior widths (the fit's limits are at -2 and +2)", fontsize=9)
    ax.set_title(f"{a.title}: where each fitted input ends, by start".lstrip(": "), fontsize=11, loc="left", color=INK, pad=16 + 15 * len(G))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=1, frameon=False, fontsize=8.5, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1)
    fig.tight_layout()
    fig.savefig(f"{a.out}_inputs.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)

    best = min(G[0][1], key=lambda q: q[1])[0]
    fig, ax = plt.subplots(figsize=(5.4, 3.3 + 0.22 * len(G)), facecolor=SURFACE)
    style(ax)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for j, (label, fits) in enumerate(G):
        d = [float(np.sqrt(np.mean([(p[n] - best[n]) ** 2 for n in names]))) for p, _ in fits]
        ax.scatter(d, [l for _, l in fits], s=52, marker=MARKS[j], color=COLOURS[j], edgecolor=SURFACE, linewidth=1.2, zorder=3, label=label)
    ax.set_xlim(left=-0.03)
    ax.set_xlabel("distance of the fitted state from the best fit of the first group,\nrms over the inputs, in prior widths", fontsize=9)
    ax.set_ylabel("image loss at the end of the fit", fontsize=9)
    ax.set_title(f"{a.title}: do the starts end in the same place?".lstrip(": "), fontsize=11, loc="left", color=INK, pad=12 + 15 * len(G))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=1, frameon=False, fontsize=8.5, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1)
    fig.tight_layout()
    fig.savefig(f"{a.out}_loss.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {a.out}_inputs.png and {a.out}_loss.png ({sum(len(f) for _, f in G)} fits)")


if __name__ == "__main__":
    main()
