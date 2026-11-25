"""Rows of several scored probes pooled: the surrogate-against-Bmad image distance beside Bmad's beam at MFFF (the
surrogate's output plane) and the row's inputs. Which quantity orders the distance across states and days? Read-only.

  python scripts/stageG_gap_pool.py PROBE[:POINT] ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
UM = 1e6
SEXT = {"S1ELkG": 1400.0, "S2ELkG": -3200.0, "S3ELkG": -1150.0, "S1ERkG": 1400.0, "S2ERkG": -3200.0, "S3ERkG": -1150.0}
MOV = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset", "S1ER_xOffset", "S1ER_yOffset"]


def rows_of(spec):
    name, point = (spec.split(":") + ["fit"])[:2]
    d = json.loads((REPO / "data" / name / "score.json").read_text())
    out = []
    for r in d["rows"]:
        if r.get("point", "fit") != point or r.get("tv_cnf_bmad_fit") is None:
            continue
        f = REPO / "data" / name / f"sample_{r['linac_id']:05d}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        k, m, x = s["knobs"], s["specs"]["MFFF"], s["specs"]["XTCAVF"]
        g = lambda q, key, sc=1.0: (q[key] * sc if q.get(key) is not None else np.nan)
        out.append(dict(
            probe=spec, day=("E300" if "E300" in name else "E331"), gap=r["tv_cnf_bmad_fit"], tv_bmad=r["tv_bmad_fit"], tv_cnf=r["tv_cnf_fit"],
            exn_d=g(m, "PDrive_norm_emit_x", UM), exn_w=g(m, "PWitness_norm_emit_x", UM), eyn_d=g(m, "PDrive_norm_emit_y", UM), eyn_w=g(m, "PWitness_norm_emit_y", UM),
            sx_d=g(m, "PDrive_sigmaSI90_x", UM), sx_w=g(m, "PWitness_sigmaSI90_x", UM), sxp_d=g(m, "PDrive_sigmaSI90_xp", UM), sxp_w=g(m, "PWitness_sigmaSI90_xp", UM),
            sz_d=g(m, "sigma_z_rms_drive", UM), sz_w=g(m, "sigma_z_rms_witness", UM), sE_d=g(m, "PDrive_sigmaSI90_energy", 1e-6), sE_w=g(m, "PWitness_sigmaSI90_energy", 1e-6),
            spacing=g(m, "bunchSpacing", UM), off=g(m, "transverseCentroidOffset", UM),
            dx=(g(m, "PWitness_median_x") - g(m, "PDrive_median_x")) * UM, dxp=(g(m, "PWitness_median_xp") - g(m, "PDrive_median_xp")) * UM,
            sz_wX=g(x, "sigma_z_rms_witness", UM), sz_dX=g(x, "sigma_z_rms_drive", UM),
            sext=float(np.sqrt(np.mean([((k[n] - c) / 300.0) ** 2 for n, c in SEXT.items()]))),
            s1el=k["S1ELkG"], mov=float(np.sqrt(np.mean([k[n] ** 2 for n in MOV])) * UM),
            f=k["drive_fraction"], delay=k["distgen:t_dist:dists:d2:avg_t:value"], charge=k["distgen:total_charge:value"],
            L1=k["L1PhaseSet"], L2=k["L2PhaseSet"], sig_d=k["distgen:t_dist:dists:d2:sigma_t:value"], sig_w=k["distgen:t_dist:dists:d1:sigma_t:value"],
            sol=k["SOL10111:solenoid_field_scale"], gun=k["GUNF:theta0_deg"], mte=k["distgen:start:MTE:value"]))
    return out


def main():
    T = [r for spec in sys.argv[1:] for r in rows_of(spec)]
    keys = [k for k in T[0] if k not in ("probe", "day", "gap", "tv_bmad", "tv_cnf")]
    c = lambda k, R=T: np.array([r[k] for r in R], float)
    gap = c("gap")
    print(f"pooled rows {len(T)} from {len(sys.argv) - 1} probes")
    print("rank correlation of the distance with each quantity: all rows | within probes (probe medians removed) | across probes (probe medians)")
    probes = sorted(set(r["probe"] for r in T))
    pm = {p: {k: np.nanmedian(c(k, [r for r in T if r["probe"] == p])) for k in keys + ["gap"]} for p in probes}
    res = []
    for k in keys:
        v = c(k)
        ok = np.isfinite(v)
        within_g = gap - np.array([pm[r["probe"]]["gap"] for r in T])
        within_v = v - np.array([pm[r["probe"]][k] for r in T])
        a = spearmanr(gap[ok], v[ok]).statistic
        w = spearmanr(within_g[ok], within_v[ok]).statistic
        x = spearmanr([pm[p]["gap"] for p in probes], [pm[p][k] for p in probes]).statistic if len(probes) > 3 else np.nan
        res.append((abs(a), k, a, w, x))
    for _, k, a, w, x in sorted(res, reverse=True):
        print(f"   {k:8s} {a:+.2f} | {w:+.2f} | {x:+.2f}")
    print("per probe (medians): " + " ".join(f"{k:>7s}" for k in ("gap", "exn_w", "exn_d", "sx_w", "sx_d", "off", "dx", "sz_wX", "sext", "mov", "f", "delay")))
    for p in sorted(probes, key=lambda p: pm[p]["gap"]):
        print(f"   {p[14:52]:38s} " + " ".join(f"{pm[p][k]:7.3g}" for k in ("gap", "exn_w", "exn_d", "sx_w", "sx_d", "off", "dx", "sz_wX", "sext", "mov", "f", "delay")))
    for k, edges in (("exn_w", [0, 10, 15, 20, 30, 45, 1e9]), ("exn_d", [0, 8, 12, 16, 22, 30, 1e9]), ("off", [0, 50, 100, 150, 250, 400, 1e9])):
        v = c(k)
        for day in ("E331", "E300"):
            dm = np.array([r["day"] == day for r in T])
            print(f"   {day} by {k}: " + "  ".join(f"[{lo:g},{hi:g}) n {(dm & (v >= lo) & (v < hi)).sum()} {np.median(gap[dm & (v >= lo) & (v < hi)]):.3f}"
                                                 for lo, hi in zip(edges[:-1], edges[1:]) if (dm & (v >= lo) & (v < hi)).sum() >= 5))


if __name__ == "__main__":
    main()
