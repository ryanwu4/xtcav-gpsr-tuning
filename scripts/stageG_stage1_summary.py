"""Stage 1 of the re-track (twobunch-s2e-rl data/energyfb_stage1_2026-11-10): summary for Ryan's evaluation.
  python scripts/stageG_stage1_summary.py -> results/stageG/stage1/{summary.txt, summary.json, stage1_overview.png}
Works on a partial run. Per row: the knobs and injector settings (manifest), and at XTCAVF the drive-witness spacing,
bunch lengths, emittances and transmission. Sensitivities = standardised coefficients of a linear fit of the spacing
on every input over the rows of the measured-scan phase region (how many um of spacing one box half-width moves)."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

XG = Path(__file__).resolve().parents[1]
S = Path("/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/energyfb_stage1_2026-11-10")
OUT = XG / "results" / "stageG" / "stage1"
INK, MUTED, FAINT, GRID, BLUE, ORANGE = "#22262E", "#6B7280", "#C9CDD4", "#ECEEF1", "#2a78d6", "#eb6834"
MEASURED = (8, 333)  # um: range of the measured E331 / E300 drive-witness separations (results/stageG/pilot/e331_match.txt, e300_match.txt)
PLAIN = {"L1PhaseSet": "L1 phase", "L2PhaseSet": "L2 phase", "L0BPhaseSet": "L0B phase", "BC14EnergyOffset": "BC14 energy setpoint",
         "BC20EnergyOffset": "BC20 energy setpoint", "distgen:t_dist:dists:d2:avg_t:value": "laser delay", "distgen:total_charge:value": "bunch charge",
         "drive_fraction": "drive charge fraction", "distgen:t_dist:dists:d1:sigma_t:value": "witness pulse length",
         "distgen:t_dist:dists:d2:sigma_t:value": "drive pulse length", "laser_timing_ps": "laser timing", "GUNF:theta0_deg": "gun phase",
         "GUNF:rf_field_scale": "gun field", "L0AF_phase_offset_deg": "L0A phase", "SOL10111:solenoid_field_scale": "gun solenoid",
         "distgen:r_dist:sigma_xy:value": "laser spot size", "distgen:r_dist:truncation_radius:value": "laser truncation radius",
         "distgen:start:MTE:value": "cathode MTE", "Q6EkG": "Q6E", "Q19851kG": "launch quad 851", "Q19871kG": "launch quad 871"}


def plain(k):
    if k in PLAIN: return PLAIN[k]
    if k.endswith("Offset"): return k.replace("_xOffset", " mover x").replace("_yOffset", " mover y")
    return k.replace("kG", " strength")


def load():
    man = {r["idx"]: r for r in json.loads((S / "manifest.json").read_text())}
    rows, failed = [], []
    for f in sorted(glob.glob(str(S / "sample_*.json"))):
        d = json.loads(Path(f).read_text()); m = man[d["idx"]]
        if not d.get("success"):
            failed.append((d["idx"], (d.get("error") or "").strip().splitlines()[-4:])); continue
        s = d["specs"]; x = s["XTCAVF"]
        if x.get("bunchSpacing") is None:
            failed.append((d["idx"], ["no beam specs at XTCAVF"])); continue
        rows.append({"idx": d["idx"], "knobs": {k: v for k, v in m["knobs"].items() if not k.endswith("FFkG")}, "inj": m["injector"],
                     "phase_region": m["phase_region"], "sextupole_region": m["sextupole_region"], "mover_range": m["mover_range"], "holdout": m["holdout"],
                     "spacing": 1e6 * x["bunchSpacing"], "sz_d": 1e6 * x["sigma_z_rms_drive"], "sz_w": 1e6 * x["sigma_z_rms_witness"],
                     "ex_d": 1e6 * x["PDrive_norm_emit_x"], "ex_w": 1e6 * x["PWitness_norm_emit_x"], "ey_d": 1e6 * x["PDrive_norm_emit_y"], "ey_w": 1e6 * x["PWitness_norm_emit_y"],
                     "T": x["transmission_total"], "T_pent": s["PENT"]["transmission_total"], "wall_min": d["wall_s"] / 60,
                     "e14": s["ENDL2F"]["mean_energy_eV"] - d["energy_feedback"]["targets_eV"]["ENDL2F"],
                     "e20": s["ENDL3F_2"]["mean_energy_eV"] - d["energy_feedback"]["targets_eV"]["ENDL3F_2"]})
    return rows, failed, len(man)


def pct(a, q): return float(np.percentile(a, q))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, failed, n_all = load()
    L = [f"Stage 1: {len(rows)} rows tracked, {len(failed)} failed, of {n_all} ({len(rows) + len(failed)} attempted)"]
    T = np.array([r["T"] for r in rows]); wall = np.array([r["wall_min"] for r in rows])
    L.append(f"time per row median {np.median(wall):.1f} min (10-90 %: {pct(wall, 10):.1f}-{pct(wall, 90):.1f})")
    L.append(f"transmission to the XTCAV: median {np.median(T):.4f}; below 99 %: {int((T < 0.99).sum())} rows, below 90 %: {int((T < 0.9).sum())} rows")
    for by, key in (("mover range", "mover_range"), ("phase region", "phase_region")):
        for v in sorted({r[key] for r in rows}):
            t = np.array([r["T"] for r in rows if r[key] == v])
            L.append(f"  {by} {v}: n {len(t)}, transmission below 99 % in {100 * np.mean(t < 0.99):.1f} % of rows, below 90 % in {100 * np.mean(t < 0.9):.1f} %")
    e14 = np.array([r["e14"] for r in rows]) / 1e6; e20 = np.array([r["e20"] for r in rows]) / 1e6
    L.append(f"energy feedback residual (beam - target): BC14 median {np.median(e14):+.2f} MeV (5-95 %: {pct(e14, 5):+.2f} .. {pct(e14, 95):+.2f}), BC20 {np.median(e20):+.2f} MeV ({pct(e20, 5):+.2f} .. {pct(e20, 95):+.2f})")
    summ = {"n_ok": len(rows), "n_failed": len(failed), "n_all": n_all, "regions": {}}
    for reg in ("measured_scans", "box"):
        R = [r for r in rows if r["phase_region"] == reg and r["T"] > 0.9]
        sp = np.array([r["spacing"] for r in R])
        d = {"n": len(R), "spacing_um_p5_p25_p50_p75_p95": [pct(sp, q) for q in (5, 25, 50, 75, 95)],
             "frac_spacing_50_300": float(np.mean((sp > 50) & (sp < 300))), "frac_spacing_negative": float(np.mean(sp < 0))}
        for k in ("sz_d", "sz_w", "ex_d", "ex_w", "ey_d", "ey_w"):
            d[k] = [pct([r[k] for r in R], q) for q in (10, 50, 90)]
        summ["regions"][reg] = d
        L.append(f"-- L1 / L2 in the {'measured-scan region' if reg == 'measured_scans' else 'whole box'}: {len(R)} rows with transmission > 90 %")
        L.append(f"  spacing at the XTCAV [um] 5 / 25 / 50 / 75 / 95 %: " + " / ".join(f"{v:.0f}" for v in d["spacing_um_p5_p25_p50_p75_p95"])
                 + f"; in 50-300 um: {100 * d['frac_spacing_50_300']:.0f} % of rows; negative (order reversed): {100 * d['frac_spacing_negative']:.0f} %")
        L.append(f"  bunch length rms [um] 10 / 50 / 90 %: drive {d['sz_d'][0]:.0f} / {d['sz_d'][1]:.0f} / {d['sz_d'][2]:.0f}, witness {d['sz_w'][0]:.0f} / {d['sz_w'][1]:.0f} / {d['sz_w'][2]:.0f}")
        L.append(f"  emittance x [um] 10 / 50 / 90 %: drive {d['ex_d'][0]:.0f} / {d['ex_d'][1]:.0f} / {d['ex_d'][2]:.0f}, witness {d['ex_w'][0]:.0f} / {d['ex_w'][1]:.0f} / {d['ex_w'][2]:.0f}; "
                 f"y: drive {d['ey_d'][0]:.1f} / {d['ey_d'][1]:.1f} / {d['ey_d'][2]:.1f}, witness {d['ey_w'][0]:.1f} / {d['ey_w'][1]:.1f} / {d['ey_w'][2]:.1f}")
    # sensitivities in the measured-scan region
    R = [r for r in rows if r["phase_region"] == "measured_scans" and r["T"] > 0.9]
    keys = list(R[0]["knobs"]) + [k for k in R[0]["inj"]]
    X = np.array([[{**r["knobs"], **r["inj"]}[k] for k in keys] for r in R], float)
    lo, hi = X.min(0), X.max(0); Xn = (X - (lo + hi) / 2) / np.where(hi > lo, (hi - lo) / 2, 1.0)
    sens = {}
    for name in ("spacing", "sz_d", "sz_w", "ex_d", "ex_w"):
        y = np.array([r[name] for r in R]); A = np.column_stack([np.ones(len(R)), Xn])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        sens[name] = {"r2": float(1 - np.var(y - A @ c) / np.var(y)), "coef": dict(zip(keys, c[1:].tolist()))}
    summ["sensitivity_measured_scans"] = sens
    L.append("-- what moves the spacing in the measured-scan region (linear fit, um per half-range of each input; R2 "
             f"{sens['spacing']['r2']:.2f}); also the drive / witness bunch length:")
    for k in sorted(keys, key=lambda k: -abs(sens["spacing"]["coef"][k]))[:12]:
        L.append(f"  {plain(k):24s} spacing {sens['spacing']['coef'][k]:+7.1f} um | drive sz {sens['sz_d']['coef'][k]:+6.1f} | witness sz {sens['sz_w']['coef'][k]:+6.1f}"
                 f"   (range {lo[keys.index(k)]:.4g} .. {hi[keys.index(k)]:.4g})")
    L.append("-- what moves the horizontal emittance at the XTCAV (um per half-range): drive, then witness")
    for name in ("ex_d", "ex_w"):
        top = sorted(keys, key=lambda k: -abs(sens[name]["coef"][k]))[:6]
        L.append(f"  {'drive' if name == 'ex_d' else 'witness'} (R2 {sens[name]['r2']:.2f}): " + ", ".join(f"{plain(k)} {sens[name]['coef'][k]:+.1f}" for k in top))
    # losses by sub-block, and against the input that drives them most (S2EL strength)
    L.append("-- losses by sub-block (sextupole strengths: around the machine readbacks / whole box; mover range): share of rows below 99 % and below 90 % transmission")
    summ["loss_by_block"] = {}
    for sr in ("measured", "box"):
        for mr in ("1mm", "2mm"):
            t = np.array([r["T"] for r in rows if r["sextupole_region"] == sr and r["mover_range"] == mr])
            summ["loss_by_block"][f"{sr}/{mr}"] = [len(t), float(np.mean(t < 0.99)), float(np.mean(t < 0.9))]
            L.append(f"  sextupoles {'near readbacks' if sr == 'measured' else 'whole box':14s} movers {mr}: n {len(t):4d}, below 99 %: {100 * np.mean(t < 0.99):4.1f} %, below 90 %: {100 * np.mean(t < 0.9):3.1f} %")
    s2 = np.array([r["knobs"]["S2ELkG"] for r in rows]); edges = np.percentile(s2, [0, 25, 50, 75, 100])
    L.append("  by S2EL strength quartile (kG, strongest first): " + ", ".join(
        f"{edges[i]:.0f}..{edges[i + 1]:.0f}: {100 * np.mean(T[(s2 >= edges[i]) & (s2 <= edges[i + 1])] < 0.99):.0f} %" for i in range(4)))
    if failed:
        L.append("-- failed rows: " + "; ".join(f"{i}: {' '.join(e)[:110]}" for i, e in failed[:8]))
    (OUT / "summary.txt").write_text("\n".join(L) + "\n"); (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(L))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.15, 0.8]}, layout="constrained")
    Rm = [r for r in rows if r["phase_region"] == "measured_scans" and r["T"] > 0.9]; Rb = [r for r in rows if r["phase_region"] == "box" and r["T"] > 0.9]
    bins = np.linspace(-300, 900, 49)
    ax[0].hist(np.clip([r["spacing"] for r in Rb], -300, 900), bins=bins, color=FAINT, label="whole box")
    ax[0].hist(np.clip([r["spacing"] for r in Rm], -300, 900), bins=bins, color=INK, alpha=0.9, label="measured-scan region", rwidth=0.82)
    ax[0].axvspan(*MEASURED, color=BLUE, alpha=0.12, lw=0); ax[0].text(MEASURED[1], ax[0].get_ylim()[1] * 0.72, " measured\n separations", color=BLUE, fontsize=9, va="top")
    ax[0].axvline(0, color=MUTED, lw=1, ls=(0, (1, 2))); ax[0].set_xlabel("drive-witness spacing at the XTCAV (µm)\nclipped at -300 / 900"); ax[0].set_ylabel("rows")
    ax[0].set_title("Spacing covered", loc="left", fontweight="bold", color=INK, fontsize=11); ax[0].legend(frameon=False, fontsize=9)
    l2 = np.array([r["knobs"]["L2PhaseSet"] for r in Rm]); l1 = np.array([r["knobs"]["L1PhaseSet"] for r in Rm]); sp = np.array([r["spacing"] for r in Rm])
    sc = ax[1].scatter(l2, sp, c=l1, cmap="Greys_r", s=9, vmin=-27.5, vmax=-18, linewidths=0)
    ax[1].axhspan(*MEASURED, color=BLUE, alpha=0.12, lw=0)
    ax[1].axhline(0, color=MUTED, lw=1, ls=(0, (1, 2))); ax[1].set_ylim(-250, 700); ax[1].set_xlabel("L2 phase (deg)"); ax[1].set_ylabel("spacing at the XTCAV (µm)")
    cb = fig.colorbar(sc, ax=ax[1], fraction=0.045, pad=0.02, boundaries=np.linspace(-26, -19.5, 64), ticks=[-26, -24, -22, -20]); cb.set_label("L1 phase (deg)"); cb.outline.set_visible(False)
    ax[1].set_title("Measured-scan region: spacing against L2", loc="left", fontweight="bold", color=INK, fontsize=11)
    top = sorted(keys, key=lambda k: -abs(sens["spacing"]["coef"][k]))[:9][::-1]
    ax[2].barh([plain(k) for k in top], [sens["spacing"]["coef"][k] for k in top], color=INK, height=0.6)
    ax[2].axvline(0, color=MUTED, lw=1); ax[2].xaxis.grid(True, color=GRID); ax[2].set_axisbelow(True); ax[2].spines["left"].set_visible(False); ax[2].tick_params(axis="y", length=0)
    ax[2].set_xlabel("spacing change over half\nthe input's range (µm)")
    ax[2].set_title("What moves the spacing", loc="left", fontweight="bold", color=INK, fontsize=11)
    fig.savefig(OUT / "stage1_overview.png", dpi=150, bbox_inches="tight", facecolor="white"); print(OUT / "stage1_overview.png")


if __name__ == "__main__":
    main()
