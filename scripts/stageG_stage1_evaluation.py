"""Stage 1 of the re-track: two checks for Ryan's evaluation, on top of scripts/stageG_stage1_summary.py.
  OMP_NUM_THREADS=4 python scripts/stageG_stage1_evaluation.py -> results/stageG/stage1/{evaluation.txt, evaluation.json, stage1_evaluation.png}
Works on a partial run.

1. How learnable the rows are, and how the error falls with the number of rows: a gradient-boosted regression of five
   XTCAV beam numbers on the 35 inputs, trained on random subsets of the stage-1 rows and scored on rows it never saw
   (the rows on held-out injector points). This is a quick stand-in for the surrogate, not the surrogate.
2. Whether stage 1 covers the measured E331 scans: the same regression (all rows) predicts the drive-witness spacing
   at the 237 prior-state scan steps of the 12 E331 runs (inputs from data/s2e_efb5_E331_prior/manifest.json), compared
   with Bmad's own spacing there (tracked separately in the same set-up) and with the measured separations; per run,
   the single L2 shift that brings the prediction onto the measured separations (the pilot's number, now with every
   other input at its prior value instead of the box centre)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

XG = Path(__file__).resolve().parents[1]
S = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/energyfb_stage1_2026-11-10")
PRIOR = XG / "data" / "s2e_efb5_E331_prior"  # the 237 E331 prior-state steps tracked in the stage-1 set-up (11-11)
PILOT = XG / "data" / "s2e_pilot_2026-11-10"
OUT = XG / "results" / "stageG" / "stage1"
INK, MUTED, FAINT, GRID, BLUE, ORANGE = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1", "#2a78d6", "#eb6834"
TARGETS = {"spacing": ("drive-witness spacing", "um", False), "sz_d": ("drive bunch length", "um", True), "sz_w": ("witness bunch length", "um", True),
           "ex_d": ("drive x emittance", "um", True), "ex_w": ("witness x emittance", "um", True)}
SPEC = {"spacing": "bunchSpacing", "sz_d": "sigma_z_rms_drive", "sz_w": "sigma_z_rms_witness", "ex_d": "PDrive_norm_emit_x", "ex_w": "PWitness_norm_emit_x"}


def load():
    man = {r["idx"]: r for r in json.loads((S / "manifest.json").read_text())}
    rows = []
    for f in sorted(glob.glob(str(S / "sample_*.json"))):
        d = json.loads(Path(f).read_text())
        if not d.get("success"): continue
        x = d["specs"]["XTCAVF"]
        if x.get("bunchSpacing") is None or x["transmission_total"] < 0.9: continue
        m = man[d["idx"]]
        rows.append({"inp": {**m["knobs"], **m["injector"]}, "holdout": m["holdout"], "phase_region": m["phase_region"], **{k: 1e6 * x[v] for k, v in SPEC.items()}})
    keys = [k for k in rows[0]["inp"] if len({r["inp"][k] for r in rows[:50]}) > 1]
    return rows, keys


def model():
    return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=0)


def main():
    rows, keys = load()
    X = np.array([[r["inp"][k] for k in keys] for r in rows], float)
    Y = {k: np.array([r[k] for r in rows]) for k in TARGETS}
    T = {k: (np.log(Y[k]) if TARGETS[k][2] else Y[k]) for k in TARGETS}  # lengths and emittances are fitted in log
    hold = np.array([r["holdout"] for r in rows]); scan = np.array([r["phase_region"] == "measured_scans" for r in rows])
    tr_all = np.flatnonzero(~hold); te = np.flatnonzero(hold); te_scan = np.flatnonzero(hold & scan)
    L = [f"Stage 1 evaluation: {len(rows)} rows with both bunches and transmission > 90 %; {len(keys)} inputs; test rows (held-out injector points): {len(te)}, "
         f"of which {len(te_scan)} in the measured-scan phase region"]
    L.append("1. Error on unseen rows against the number of training rows (quick gradient-boosted regression; spacing in um, others as relative error):")
    sizes = [n for n in (250, 500, 1000, 2000) if n < len(tr_all)] + [len(tr_all)]
    rng = np.random.default_rng(0); curve = {k: [] for k in TARGETS}
    for n in sizes:
        res = {k: [] for k in TARGETS}
        for _ in range(1 if n == len(tr_all) else 3):
            idx = rng.choice(tr_all, n, replace=False)
            for k in TARGETS:
                p = model().fit(X[idx], T[k][idx]).predict(X)
                e_all, e_scan = p[te] - T[k][te], p[te_scan] - T[k][te_scan]
                res[k].append((np.sqrt(np.mean(e_all**2)), np.sqrt(np.mean(e_scan**2)), 1 - np.var(e_all) / np.var(T[k][te])))
        for k in TARGETS: curve[k].append([float(v) for v in np.mean(res[k], axis=0)])
        L.append(f"  {n:5d} rows: " + "; ".join(
            (f"spacing {curve[k][-1][0]:.0f} um ({curve[k][-1][1]:.0f} in the scan region, R2 {curve[k][-1][2]:.2f})" if k == "spacing"
             else f"{TARGETS[k][0]} {100 * (np.exp(curve[k][-1][0]) - 1):.0f} % (R2 {curve[k][-1][2]:.2f})") for k in TARGETS))
    sd = float(np.std(Y["spacing"][te])); L.append(f"  for scale: the spacing varies by {sd:.0f} um rms over the test rows ({np.std(Y['spacing'][te_scan]):.0f} um in the scan region)")

    # 2. the measured E331 scans
    full = model().fit(X, T["spacing"])
    man = {r["idx"]: r for r in json.loads((PRIOR / "manifest.json").read_text())}
    score = json.loads((PRIOR / "score.json").read_text())["rows"]
    lo, hi = X.min(0), X.max(0)

    def inputs(r, l2_shift=0.0):
        m = man[r["idx"]]; v = {**m["knobs"], **m["injector"], "BC14EnergyOffset": 0.0, "BC20EnergyOffset": 0.0}
        v["L2PhaseSet"] = v["L2PhaseSet"] + l2_shift
        return [v[k] for k in keys]

    P0 = np.array([inputs(r) for r in score]); out = [keys[j] for j in range(len(keys)) if (P0[:, j] < lo[j]).any() or (P0[:, j] > hi[j]).any()]
    pred = full.predict(P0); bmad = np.array([r["spacing_bmad_um"] for r in score]); meas = np.array([r["sep_meas_um"] for r in score])
    L.append(f"2. The 237 prior-state E331 scan steps (12 runs). Inputs outside the stage-1 range: {', '.join(out) if out else 'none'}")
    L.append(f"  regression against Bmad's own spacing at these steps: rms difference {np.sqrt(np.mean((pred - bmad) ** 2)):.0f} um, median {np.median(pred - bmad):+.0f} um "
             f"(Bmad spacing there: {np.percentile(bmad, 5):.0f} .. {np.percentile(bmad, 95):.0f} um, 5-95 %)")
    L.append(f"  measured separations at these steps: {np.percentile(meas, 5):.0f} .. {np.percentile(meas, 95):.0f} um; prediction at the prior L2: rms difference {np.sqrt(np.mean((pred - meas) ** 2)):.0f} um")
    # the pilot's rows: tracked independently with the stage-1 set-up (other inputs at the box centre)
    pm = {r["idx"]: r for r in json.loads((PILOT / "manifest.json").read_text())}; px, ps = [], []
    for f in sorted(glob.glob(str(PILOT / "sample_*.json"))):
        d = json.loads(Path(f).read_text()); v = {"BC14EnergyOffset": 0.0, "BC20EnergyOffset": 0.0, **pm[d["idx"]]["knobs"], **pm[d["idx"]]["injector"]}
        px.append([v[k] for k in keys]); ps.append(1e6 * d["specs"]["XTCAVF"]["bunchSpacing"])
    px, ps = np.array(px), np.array(ps); ins = ((px >= lo) & (px <= hi)).all(1) & (np.abs(ps) < 400); pp = full.predict(px[ins]) - ps[ins]
    L.append(f"  same check on the {int(ins.sum())} pilot rows inside the stage-1 range (same Bmad build and set-up, other inputs at the box centre): rms difference "
             f"{np.sqrt(np.mean(pp ** 2)):.0f} um, median {np.median(pp):+.0f} um")
    L.append("  so this quick regression is good to about 30 um (about 1 deg of L2) and reads high where the spacing is small; the L2 shifts below carry that uncertainty")
    shifts = np.arange(-6.0, 3.01, 0.25); per_run = {}
    for run in sorted({r["run"] for r in score}):
        rr = [r for r in score if r["run"] == run]; m_ = np.array([r["sep_meas_um"] for r in rr])
        cost = [float(np.sqrt(np.mean((full.predict(np.array([inputs(r, s) for r in rr])) - m_) ** 2))) for s in shifts]
        k = int(np.argmin(cost)); per_run[run] = {"L2_shift_deg": float(shifts[k]), "rms_after_um": cost[k], "rms_at_prior_um": cost[int(np.argmin(np.abs(shifts)))]}
        L.append(f"  run {run}: L2 shift {shifts[k]:+.2f} deg brings the predicted spacing onto the measured separations (rms {per_run[run]['rms_at_prior_um']:.0f} -> {cost[k]:.0f} um)")
    sh = np.array([p["L2_shift_deg"] for p in per_run.values()])
    L.append(f"  L2 shift over the 12 runs: median {np.median(sh):+.2f} deg, range {sh.min():+.2f} .. {sh.max():+.2f} (pilot, other inputs at the box centre: median -2.50, -3.75 .. -1.35)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
    (OUT / "evaluation.json").write_text(json.dumps({"n_rows": len(rows), "sizes": sizes, "curve": curve, "e331": per_run, "inputs_outside": out}, indent=1))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    ax[0].plot(sizes, [c[0] for c in curve["spacing"]], color=FAINT, lw=2, marker="o", ms=6, label="whole box")
    ax[0].plot(sizes, [c[1] for c in curve["spacing"]], color=INK, lw=2, marker="o", ms=6, label="measured-scan region")
    ax[0].set_xscale("log"); ax[0].set_xticks(sizes); ax[0].set_xticklabels([str(n) for n in sizes]); ax[0].minorticks_off(); ax[0].set_ylim(0, None)
    ax[0].yaxis.grid(True, color=GRID); ax[0].set_axisbelow(True); ax[0].set_xlabel("training rows"); ax[0].set_ylabel("error on unseen rows (µm rms)")
    ax[0].set_title("Spacing: error against rows", loc="left", fontweight="bold", color=INK, fontsize=11); ax[0].legend(frameon=False, fontsize=9)
    for k, c, lab, dy in (("sz_d", INK, "drive bunch length", 7), ("sz_w", MUTED, "witness bunch length", -7), ("ex_d", BLUE, "drive x emittance", 7), ("ex_w", ORANGE, "witness x emittance", -7)):
        v = [100 * (np.exp(q[0]) - 1) for q in curve[k]]
        ax[1].plot(sizes, v, color=c, lw=2, marker="o", ms=6)
        ax[1].annotate(lab, (sizes[-1], v[-1]), xytext=(8, dy), textcoords="offset points", color=c, fontsize=9, va="center", annotation_clip=False)
    ax[1].set_xscale("log"); ax[1].set_xticks(sizes); ax[1].set_xticklabels([str(n) for n in sizes]); ax[1].minorticks_off(); ax[1].set_ylim(0, None)
    ax[1].set_xlim(sizes[0] * 0.9, sizes[-1] * 2.6); ax[1].yaxis.grid(True, color=GRID); ax[1].set_axisbelow(True)
    ax[1].set_xlabel("training rows"); ax[1].set_ylabel("relative error on unseen rows (%)")
    ax[1].set_title("Bunch lengths and emittances", loc="left", fontweight="bold", color=INK, fontsize=11)
    lim = (-120, 380)
    ax[2].plot(lim, lim, color=FAINT, lw=1); ax[2].scatter(ps[ins], full.predict(px[ins]), s=10, color=BLUE, linewidths=0, label="pilot rows")
    ax[2].scatter(bmad, pred, s=10, color=INK, linewidths=0, label="E331 prior-state steps"); ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    ax[2].set_xlim(lim); ax[2].set_ylim(lim); ax[2].set_aspect("equal"); ax[2].set_xlabel("spacing tracked by Bmad (µm)")
    ax[2].set_ylabel("predicted from stage-1 rows (µm)"); ax[2].set_title("Rows tracked separately", loc="left", fontweight="bold", color=INK, fontsize=11)
    fig.savefig(OUT / "stage1_evaluation.png", dpi=150, bbox_inches="tight", facecolor="white"); print(OUT / "stage1_evaluation.png")


if __name__ == "__main__":
    main()
