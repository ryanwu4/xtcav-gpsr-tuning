"""Stage E step selection for the E331 runs: which L2 scan steps to fit.

Same per-step test as Stage D3 (stageD3_step_select.py): real energy-gated drive-witness
separation (per-shot medians, stageE_real_features.py) against the matched FACET2-S2E scan
(stageE_s2e_scan.py), after one fitted L2 offset per run. A step PASSES when

  1. bands separable   real median separation >= FLOOR_UM
  2. matched           |sim - real| <= max(ABS_TOL_UM, REL_TOL * real)

Differences from D3 (Ryan, 2026-11-02): each E331 run has ONE TCAV sign, used for both curves; and
up to TWO windows per run, one on each side of the real separation minimum (screen full
compression). Each window grows from its scan end toward the minimum and stops before the first
sustained divergence (>= RUN_FAIL consecutive failing steps); deep compression is thereby left
out, as in D3. The L2 offset is fitted on the side with more steps (the under-compressed branch in
every E331 run), and the BC14 BLEN peak of the S2E scan vs the real one is reported as a check.

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_step_select.py [--flip-sign]
-> results/stageE/step_selection_s2e_{labelsign,flipsign}.json, off_run_window_s2e_*.json, figures/step_selection_s2e_*.png
   (11-03: tagged outputs, so this never overwrites the model-free windows of stageE_windows.py that the fits use;
   --flip-sign compares each run with the S2E sims at the opposite Bmad TCAV sign, stageE_s2e_scan.py --flip-sign.
   By the image pairing, E331 camera +90 = Bmad +V, i.e. the label-sign sims are the physical sign for E331.)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageD3_step_select import ABS_TOL_UM, FLOOR_UM, REL_TOL, RUN_FAIL, align, per_step  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S2R = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results")
OUT = REPO / "results" / "stageE"
L2REF = json.loads((OUT / "l2ref_bc14.json").read_text())
STREAKED = [d for d in L2REF if d != "E331_16035"]


def grow(order, passed):
    """Steps of one window: from order[0] (a scan end) inward, up to the last passing step
    before the first run of RUN_FAIL consecutive failures."""
    p = passed[order]
    end = len(order)
    for j in range(len(order)):
        if not p[j] and np.all(~p[j:j + RUN_FAIL]) and j + RUN_FAIL <= len(order):
            end = j
            break
    last = max([j for j in range(end) if p[j]], default=-1)
    return [int(i) for i in order[:last + 1]]


def select(ds, flip=False, v2=False):
    mc = json.loads((S2R / "tier1_sim_scans" / ds / "machine_config.json").read_text())
    sign = {"+90": 1.0, "-90": -1.0}[mc["xtcav_sign"]]
    l2ref = L2REF[ds]
    R = np.load(S2R / "tier0_real_features" / ds / ("features_rowref2.npz" if v2 else "features.npz"))
    sv = np.asarray(mc["L2_scan_vals_deg"], float)
    n = len(sv)
    rp, rlo, rhi = per_step(R["eg_sep_median_um"], R["step"], R["streak_sign"], n, sign)
    run_dir = S2R / "tier1_sim_scans" / ds / (f"l2ref{l2ref:+.2f}_e331beam" + ("_flipsign" if flip else "")
                                              + ("_specswap" if v2 else ""))
    S = np.load(run_dir / "features.npz")
    sel = S["streak_sign"] == (-sign if flip else sign)
    o = np.argsort(S["scan_val"][sel])
    ssv, ssep = S["scan_val"][sel][o], S["eg_sep_median_um"][sel][o]
    i_min = int(np.nanargmin(np.where(rp >= 0, rp, np.nan)))
    sides = {"start": np.arange(0, i_min), "end": np.arange(n - 1, i_min, -1)}
    big = max(sides, key=lambda k: len(sides[k]))
    mask = np.zeros(n, bool)
    mask[sides[big]] = True
    mask &= rp >= FLOOR_UM
    d = align(sv, rp, ssv, ssep, mask)
    sp = np.interp(sv, ssv - d, ssep, left=np.nan, right=np.nan)
    tol = np.maximum(ABS_TOL_UM, REL_TOL * rp)
    passed = (rp >= FLOOR_UM) & np.isfinite(sp) & (np.abs(sp - rp) <= tol)
    windows = {k: sorted(grow(v, passed)) for k, v in sides.items()}
    kept = sorted(set(windows["start"]) | set(windows["end"]))
    # BC14 check: S2E coherent-power proxy peak vs the real BLEN plateau centre
    summ = json.loads((run_dir / "summary.json").read_text())
    st = [(v["scan_val"], v["ENDBC14_2"]["int_lambda2_per_mm"]) for v in summ["steps"].values()]
    st.sort()
    sim_b14 = float(st[int(np.argmax([x[1] for x in st]))][0] + d)
    b = np.asarray(mc["bc14_blen_per_step"])
    real_b14 = float(np.mean(sv[b >= 0.97 * np.nanmax(b)]))
    return {"dataset": ds, "sign": sign, "l2ref_sim_deg": l2ref, "delta_deg": d, "l2ref_real_deg": l2ref + d,
            "scan_vals_deg": sv.tolist(), "i_min": i_min, "real": rp.tolist(), "real_iqr": [rlo.tolist(), rhi.tolist()],
            "sim": sp.tolist(), "passed": passed.tolist(), "windows": windows, "kept_steps": kept,
            "kept_scan_deg": [float(sv[i]) for i in kept], "n_kept": len(kept),
            "bc14_peak_scan_real": real_b14, "bc14_peak_scan_sim_aligned": sim_b14,
            "criteria": {"floor_um": FLOOR_UM, "abs_tol_um": ABS_TOL_UM, "rel_tol": REL_TOL, "run_fail": RUN_FAIL}}


def figure(res, path):
    n = len(res)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.1 * rows), squeeze=False)
    for ax, (ds, r) in zip(axes.flat, res.items()):
        sv, rp, sp = (np.asarray(r[k], float) for k in ("scan_vals_deg", "real", "sim"))
        for i in r["kept_steps"]:
            ax.axvspan(sv[i] - 0.125, sv[i] + 0.125, color="#d7f0dd", lw=0)
        ax.plot(sv, rp, "o", ms=3, color="#22262E", label="real")
        ax.plot(sv, sp, "-", color="#2a78d6", lw=1.5, label="S2E (aligned)")
        ax.axhline(FLOOR_UM, color="#9aa0a8", lw=0.8, ls="--")
        ax.set_title(f"{ds[5:]} ({'+' if r['sign'] > 0 else '−'}90°): {r['n_kept']} steps", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.supxlabel("L2 scan value [deg]", fontsize=9)
    fig.supylabel("drive–witness separation [µm]", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip-sign", action="store_true")
    ap.add_argument("--v2", action="store_true", help="11-03 audit fixes: S2E with the swapped Q0D / Q2D supplies "
                    "(stageE_s2e_scan.py --spectrometer-swap) vs real features with the fit targets' row convention "
                    "(stageE_real_features.py --rowref2)")
    args = ap.parse_args()
    tag = ("_s2e_flipsign" if args.flip_sign else "_s2e_labelsign") + ("_v2" if args.v2 else "")
    res = {}
    for ds in STREAKED:
        try:
            res[ds] = select(ds, args.flip_sign, args.v2)
        except FileNotFoundError as e:
            print(f"{ds}: missing {e.filename}")
            continue
        r = res[ds]
        print(f"{ds}: delta {r['delta_deg']:+.2f} deg -> L2_ref {r['l2ref_real_deg']:.2f}; windows "
              f"start {len(r['windows']['start'])} / end {len(r['windows']['end'])} steps; min at scan "
              f"{r['scan_vals_deg'][r['i_min']]:+.2f}; BC14 peak real {r['bc14_peak_scan_real']:+.2f} vs S2E "
              f"{r['bc14_peak_scan_sim_aligned']:+.2f}", flush=True)
    (OUT / f"step_selection{tag}.json").write_text(json.dumps(res, indent=1))
    figure(res, OUT / "figures" / f"step_selection{tag}.png")
    off_window(res, tag)


def off_window(res, tag):
    """Window of the TCAV-off run 16035 (no separation to compare): on each side of its BC14 BLEN
    plateau, the steps at least as far from the plateau centre as the streaked runs' windows reach
    there (median over runs of their closest kept step); L2 reference = BC14 anchor + the streaked
    runs' median alignment offset."""
    ds = "E331_16035"
    mc = json.loads((S2R / "tier1_sim_scans" / ds / "machine_config.json").read_text())
    sv = np.asarray(mc["L2_scan_vals_deg"], float)
    b = np.asarray(mc["bc14_blen_per_step"])
    c = float(np.mean(sv[b >= 0.97 * np.nanmax(b)]))
    def closest(side):                            # per run its closest kept step on that side; median
        per_run = []
        for r in res.values():
            v, b14 = np.asarray(r["scan_vals_deg"]), r["bc14_peak_scan_real"]
            ks = [abs(v[i] - b14) for i in r["kept_steps"] if (np.sign(v[i] - b14) == side)]
            if ks:
                per_run.append(min(ks))
        return float(np.median(per_run)) if per_run else None
    lim = {+1: closest(+1), -1: closest(-1)}
    keep = [i for i in range(len(sv)) if (lim[int(np.sign(sv[i] - c) or 1)] is not None
                                          and abs(sv[i] - c) >= lim[int(np.sign(sv[i] - c) or 1)])]
    delta = float(np.median([r["delta_deg"] for r in res.values()]))
    out = {"dataset": ds, "bc14_centre_scan": c, "min_distance_deg": {str(k): v for k, v in lim.items()},
           "l2_ref": L2REF[ds] + delta, "delta_deg": delta, "kept_steps": keep}
    (OUT / f"off_run_window{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"{ds}: {len(keep)} steps (|scan - BC14 centre| >= {lim}), L2_ref {out['l2_ref']:.2f}")


if __name__ == "__main__":
    main()
