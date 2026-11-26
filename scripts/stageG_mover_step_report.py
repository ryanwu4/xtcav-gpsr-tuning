"""Step-size report for the sextupole-mover Jacobian measurement (Ryan 11-26), from
  results/stageG/mover_jacobian/jacobian_<tag>.json   surrogate: autodiff slope + finite steps, per state
  results/stageG/mover_jacobian/noise.json            shot-to-shot noise (DTOTR2 TCAV-off shots, IP BPMs)
  results/stageG/mover_jacobian/bmadfd_<name>.json    Bmad finite steps at one state (optional)

Measured quantities (what the calibration would record), per mover axis:
  scr_curve     DTOTR2 x per energy row, its shape (each step's mean shift removed): rms over rows    [screen um]
  scr_align     DTOTR2 drive - witness x                                                              [screen um]
  ip_slice_x/y  IP centroid of each energy slice, shape (mean shift removed): rms over slices          [um]
  ip_mean_x/y   IP centroid of the whole beam (the slices' mean shift)                                [um]
  ip_align_x/y  IP drive - witness centroid                                                           [um]
For each: the response to a step (2 h |J| for a +-h pair), the linear range (largest step whose central difference
stays within 10 % of the autodiff slope, and the same for a one-sided step), and the noise-limited smallest step
for a 10 % slope from N shots per setting (central: h >= 5 sqrt(2) sigma / (sqrt(N) |J|); one-sided: twice that).

  python scripts/stageG_mover_step_report.py --tag v1 [--bmad s2e_moverfd_E300_2026-11-26]
-> results/stageG/mover_jacobian/report_<tag>.{json,txt}
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
D = REPO / "results/stageG/mover_jacobian"
TOL = 0.10
SHOTS = (50, 200)


def vec(keys, f, prefix):
    idx = [i for i, k in enumerate(keys) if k.startswith(prefix + "[")]
    return np.array([f[i] for i in idx], float)


def measures(keys, f):
    """Measured quantities of one evaluation f (vector over keys): dict name -> np.array (vector or length-1)."""
    g = lambda k: np.array([f[keys.index(k)]], float)
    out = {"scr_curve": vec(keys, f, "scr_row_x"), "scr_align": g("scr_align_x")}
    for p in ("x", "y"):
        out[f"ip_slice_{p}"] = vec(keys, f, f"ip_slice_{p}")
        out[f"ip_align_{p}"] = g(f"ip_align_{p}")
    return out


def change(name, a, b):
    """Change b - a of a measured quantity, as a vector; curves / slices with their mean shift removed."""
    d = b - a
    ok = np.isfinite(d)
    d = d[ok]
    if name in ("scr_curve", "ip_slice_x", "ip_slice_y"):
        d = d - d.mean()
    return d


def rms(v):
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def noise_sigma(noise, session):
    """Per-shot sigma of each measured quantity: DTOTR2 from the session's TCAV-off shots, the IP y plane from the
    BPMs (E300; robust spread, whole-beam orbit, used per slice and per bunch), the IP x plane not measured."""
    if session == "E331":
        dt = noise["dtotr2"]["E331_16035"]["median_std"]
    else:
        runs = [r for r in noise["dtotr2"] if not r.startswith("E331")]
        dt = {k: float(np.median([noise["dtotr2"][r]["median_std"][k] for r in runs])) for k in noise["dtotr2"][runs[0]]["median_std"]}
    bp = noise["ip_bpm"]
    y = float(np.median([bp[r]["ip_y_robust"] for r in bp]))
    return {"scr_curve": dt["curve_shape_rms_std"], "scr_align": dt["align"], "ip_slice_y": y, "ip_align_y": y,
            "ip_slice_x": float("nan"), "ip_align_x": float("nan")}


def state_table(st, movers, sizes, sig):
    keys, f0, J = st["keys"], np.array(st["f0"]), np.array(st["J_per_um"])
    fd = {(s["mover"], s["h_um"], s["sign"]): (None if s["f"] is None else np.array(s["f"])) for s in st["steps"]}
    m0 = measures(keys, f0)
    rows = {}
    for j, mv in enumerate(movers):
        jm = measures(keys, J[:, j])                         # autodiff slope per um, same structure
        for name in m0:
            jv = change(name, np.zeros_like(jm[name]), jm[name])
            # the reference slope: autodiff, unless the 50 / 100 um central differences disagree with it by more than
            # TOL (binned quantities whose bin coordinate the mover moves: autodiff misses particles changing bins);
            # then the 50 um central difference
            ref_src = "autodiff"
            fp, fm = fd.get((mv, 50, 1)), fd.get((mv, 50, -1))
            if fp is not None and fm is not None:
                c50 = change(name, measures(keys, fm)[name], measures(keys, fp)[name]) / 100.0
                n = min(len(c50), len(jv))
                if rms(jv) > 0 and rms(c50[:n] - jv[:n]) / rms(jv) > TOL:
                    jv, ref_src = c50, "fd50"
            slope = rms(jv)                                   # |J| per um (rms over rows / slices)
            rec = {"J_per_100um": slope * 100, "ref": ref_src, "resp": {}, "central_err": {}, "onesided_err": {}}
            for h in sizes:
                fp, fm = fd.get((mv, h, 1)), fd.get((mv, h, -1))
                if fp is None or fm is None:
                    continue
                mp, mm = measures(keys, fp), measures(keys, fm)
                c = change(name, mm[name], mp[name]) / (2 * h)
                o = change(name, m0[name], mp[name]) / h
                n = min(len(c), len(jv))
                rec["resp"][h] = rms(change(name, m0[name], mp[name]))
                rec["central_err"][h] = rms(c[:n] - jv[:n]) / slope if slope > 0 else float("nan")
                rec["onesided_err"][h] = rms(o[:n] - jv[:n]) / slope if slope > 0 else float("nan")

            def hlin(err):
                """Largest step from 50 um up whose slope error stays within TOL at every size up to it (steps under
                50 um are left out: there the binned quantities' differences are particles changing bins)."""
                best = 0
                for h in [s for s in sizes if s >= 50]:
                    if h in err and np.isfinite(err[h]) and err[h] <= TOL:
                        best = h
                    else:
                        break
                return best
            rec["h_lin_central"], rec["h_lin_onesided"] = hlin(rec["central_err"]), hlin(rec["onesided_err"])
            s = sig.get(name, float("nan"))
            rec["sigma_shot"] = s
            for N in SHOTS:
                hc = 5 * np.sqrt(2) * s / (np.sqrt(N) * slope) if slope > 0 else float("inf")
                rec[f"h_min_central_N{N}"] = float(hc)
                rec[f"h_min_onesided_N{N}"] = float(2 * hc)
            rows[(mv, name)] = rec
    return rows


def bmad_table(bm, sur_state, movers):
    """Bmad central slopes at each size against Bmad's smallest-size slope (its own linearity) and against the
    surrogate's autodiff slope at the same state (sign and size)."""
    keys = bm["keys"]
    base = next(r for r in bm["rows"] if r["delta_key"] is None)
    f0 = np.array(base["f"])
    by = {(r["delta_key"], r["delta_um"], r["delta_sign"]): np.array(r["f"]) for r in bm["rows"] if r["delta_key"] and r["f"] is not None}
    sizes = sorted({r["delta_um"] for r in bm["rows"] if r["delta_key"]})
    J = np.array(sur_state["J_per_um"])
    skeys = sur_state["keys"]
    m0 = measures(keys, f0)
    out = {}
    for j, mv in enumerate(movers):
        jm = measures(skeys, J[:, j])
        for name in m0:
            jv = change(name, np.zeros_like(jm[name]), jm[name])
            slopes = {}
            for h in sizes:
                if (mv, h, 1) not in by or (mv, h, -1) not in by:
                    continue
                c = change(name, measures(keys, by[(mv, h, -1)])[name], measures(keys, by[(mv, h, 1)])[name]) / (2 * h)
                slopes[h] = c
            if not slopes:
                continue
            ref = slopes[min(slopes)]
            rec = {"bmad_J_per_100um": rms(ref) * 100, "sur_J_per_100um": rms(jv) * 100}
            n = min(len(ref), len(jv))
            rec["sur_vs_bmad_cos"] = float(np.dot(ref[:n], jv[:n]) / (np.linalg.norm(ref[:n]) * np.linalg.norm(jv[:n]) + 1e-30)) if n > 1 else float(np.sign(ref[0] * jv[0]))
            rec["sur_over_bmad"] = rms(jv[:n]) / rms(ref[:n]) if rms(ref[:n]) > 0 else float("nan")
            rec["bmad_central_err_vs_smallest"] = {h: rms(c[:len(ref)] - ref[:len(c)]) / rms(ref) for h, c in slopes.items()}
            rec["bmad_resp"] = {h: rms(change(name, m0[name], measures(keys, by[(mv, h, 1)])[name])) for h in slopes}
            out[(mv, name)] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--bmad", default=None)
    a = ap.parse_args()
    jac = json.loads((D / f"jacobian_{a.tag}.json").read_text())
    noise = json.loads((D / "noise.json").read_text())
    movers, sizes = jac["movers"], jac["sizes_um"]
    report = {"tol": TOL, "shots": SHOTS, "states": {}}
    lines = []
    for st in jac["states"]:
        ses = "E331" if st["state"].startswith("E331") else "E300"
        tab = state_table(st, movers, sizes, noise_sigma(noise, ses))
        report["states"][st["state"]] = {f"{mv}|{nm}": r for (mv, nm), r in tab.items()}
        lines.append(f"\n== {st['state']}  (spacing {st.get('spacing_um', float('nan')):.0f} um; noise from {ses})")
        lines.append(f"{'mover':13s} {'quantity':12s} {'|J|/100um':>9s} {'lin(c)':>6s} {'lin(1s)':>7s} {'sig/shot':>8s} "
                     f"{'hmin c N50':>10s} {'N200':>6s} {'hmin 1s N50':>11s} {'N200':>6s}  resp at 50/100/200/400/1000 um")
        for (mv, nm), r in tab.items():
            resp = " ".join(f"{r['resp'].get(h, float('nan')):6.1f}" for h in (50, 100, 200, 400, 1000))
            lines.append(f"{mv:13s} {nm:12s} {r['J_per_100um']:9.2f} {r['h_lin_central']:6d} {r['h_lin_onesided']:7d} "
                         f"{r['sigma_shot']:8.1f} {r['h_min_central_N50']:10.0f} {r['h_min_central_N200']:6.0f} "
                         f"{r['h_min_onesided_N50']:11.0f} {r['h_min_onesided_N200']:6.0f}  {resp}")
    # summary over the states: the quantities each kind of mover is measured with
    primary = {"x": ["scr_curve", "scr_align", "ip_slice_x", "ip_align_x"], "y": ["ip_slice_y", "ip_align_y"]}
    summ = {}
    lines.append("\n== Summary over all states (linear range: smallest over the states; minimum step: largest over the states)")
    lines.append(f"{'mover':13s} {'quantity':12s} {'|J|/100um':>13s} {'lin c':>6s} {'lin 1s':>6s} {'hmin c N50':>10s} {'N200':>5s} {'hmin 1s N50':>11s} {'N200':>5s}")
    for mv in movers:
        for nm in primary[mv.split("_")[1][0]]:
            recs = [report["states"][s][f"{mv}|{nm}"] for s in report["states"]]
            js = [r["J_per_100um"] for r in recs]
            row = {"J_per_100um_range": [min(js), max(js)], "h_lin_central": min(r["h_lin_central"] for r in recs),
                   "h_lin_onesided": min(r["h_lin_onesided"] for r in recs)}
            for k in ("h_min_central_N50", "h_min_central_N200", "h_min_onesided_N50", "h_min_onesided_N200"):
                v = [r[k] for r in recs if np.isfinite(r[k])]
                row[k] = max(v) if v else float("nan")
            summ[f"{mv}|{nm}"] = row
            lines.append(f"{mv:13s} {nm:12s} {min(js):6.1f}-{max(js):6.1f} {row['h_lin_central']:6d} {row['h_lin_onesided']:6d} "
                         f"{row['h_min_central_N50']:10.0f} {row['h_min_central_N200']:5.0f} {row['h_min_onesided_N50']:11.0f} {row['h_min_onesided_N200']:5.0f}")
    report["summary"] = summ
    # side effects: relative change of the IP emittances and sizes for a step of h (largest over the states)
    lines.append("\n== Side effects: largest |relative change| over states and bunches at a step of 100 / 200 / 400 um")
    side = {}
    for mv in movers:
        out = {}
        for q in ("emit_x", "emit_y", "sig_x", "sig_y"):
            vals = {}
            for h in (100, 200, 400):
                worst = 0.0
                for st in jac["states"]:
                    keys, f0 = st["keys"], np.array(st["f0"])
                    for s in st["steps"]:
                        if s["mover"] == mv and s["h_um"] == h and s["f"] is not None:
                            for b in ("drive", "witness"):
                                i = keys.index(f"ip_{q}_{b}")
                                worst = max(worst, abs(s["f"][i] / f0[i] - 1.0))
                vals[h] = worst
            out[q] = vals
        side[mv] = out
        lines.append(f"{mv:13s} " + "  ".join(f"{q} " + "/".join(f"{100 * out[q][h]:4.1f}%" for h in (100, 200, 400)) for q in out))
    report["side_effects"] = side
    if a.bmad:
        bm = json.loads((D / f"bmadfd_{a.bmad}.json").read_text())
        row = bm["model_row"]
        sur = next(s for s in jac["states"] if s["state"].startswith("E300") and s.get("row") == row)
        bt = bmad_table(bm, sur, movers)
        report["bmad"] = {f"{mv}|{nm}": r for (mv, nm), r in bt.items()}
        lines.append(f"\n== Bmad finite steps at {bm['probe']} run {bm['run']} step {bm['step']} (model row {row}) against the surrogate there")
        lines.append(f"{'mover':13s} {'quantity':12s} {'Bmad/100um':>10s} {'sur/100um':>9s} {'sur/Bmad':>8s} {'cos':>6s}  Bmad slope error vs its 50 um slope at 150/400/1000 um   Bmad resp 50/150/400/1000")
        for (mv, nm), r in bt.items():
            e = r["bmad_central_err_vs_smallest"]
            lines.append(f"{mv:13s} {nm:12s} {r['bmad_J_per_100um']:10.2f} {r['sur_J_per_100um']:9.2f} {r['sur_over_bmad']:8.2f} "
                         f"{r['sur_vs_bmad_cos']:6.2f}  " + " ".join(f"{e.get(h, float('nan')):6.2f}" for h in (150.0, 400.0, 1000.0))
                         + "   " + " ".join(f"{r['bmad_resp'].get(h, float('nan')):6.1f}" for h in (50.0, 150.0, 400.0, 1000.0)))
    (D / f"report_{a.tag}.json").write_text(json.dumps(report, indent=1, default=float))
    (D / f"report_{a.tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
