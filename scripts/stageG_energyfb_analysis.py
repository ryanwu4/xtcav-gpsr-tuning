"""Stage G energy-reference test: per-run look at an energy-feedback probe vs its no-feedback twin (same rows).
For each run: the BC14 compression peak (L2 set phase at minimum BL14888 drive sigma_z, parabola through the three
lowest points) in both frames; the L2 shift that maps the feedback frame's BL14888 drive sigma_z curve onto the twin's
(median over steps of L2_twin(sigma_z) - L2_fb, twin curve interpolated on its monotonic side of the minimum); BL11356
sigma_z; transmission at each recorded element (median over the run's steps; a fully lost beam counts as 0, an element
the probe did not record is left out); and the rows with no beam at XTCAVF.

  python scripts/stageG_energyfb_analysis.py s2e_efb_E331_prior s2e_probe_E331_gs
-> results/stageG/identifiability/energyfb_analysis_<probe>.{json,txt}
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ELES = ("BL14888", "BEGBC20", "S1EL#1", "S2EL#1", "S2ER#1", "S1ER#1", "MFFF", "XTCAVF", "PENT")


def load(probe, point):
    pdir = REPO / "data" / probe
    rows = [q for q in json.loads((pdir / "probe.json").read_text())["rows"] if q["point"] == point]
    out = {}
    for q in rows:
        f = pdir / f"sample_{q['idx']:05d}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        sp = d.get("specs", {})
        tr = {e: float(sp[e].get("transmission_total", 0.0)) if e in sp else np.nan for e in ELES}
        bl = sp.get("BL14888", {})
        out[q["idx"]] = {**q, "l2_deg": d["knobs"]["L2PhaseSet"], "trans": tr,
                         "bl14_drive_um": 1e6 * bl.get("sigma_z_rms_drive", np.nan),
                         "bl14_total_um": 1e6 * bl.get("sigma_z_rms_total", np.nan),
                         "bl11_total_um": 1e6 * sp.get("BL11356", {}).get("sigma_z_rms_total", np.nan),
                         "ebc20_MeV": 1e-6 * sp.get("BEGBC20", {}).get("mean_energy_eV", np.nan)}
    return out


def peak(l2, sz):
    """L2 phase of minimum sigma_z: vertex of the parabola through the three lowest points (or the lowest point
    when it sits at the scan edge)."""
    o = np.argsort(l2)
    l2, sz = np.asarray(l2)[o], np.asarray(sz)[o]
    i = int(np.nanargmin(sz))
    if i == 0 or i == len(sz) - 1:
        return float(l2[i]), "edge"
    a, b, _ = np.polyfit(l2[i - 1:i + 2], sz[i - 1:i + 2], 2)
    return float(-b / (2 * a)) if a > 0 else float(l2[i]), "vertex"


def l2_shift(fb, tw):
    """Median over feedback-frame steps of L2_twin(sigma_z_fb) - L2_fb, on the long-bunch side of the twin's minimum
    (sigma_z falls with L2 there), with only steps whose sigma_z the twin curve spans."""
    t = sorted(tw, key=lambda q: q["l2_deg"])
    i = int(np.nanargmin([q["bl14_drive_um"] for q in t]))
    x = np.array([q["l2_deg"] for q in t[:i + 1]])
    y = np.array([q["bl14_drive_um"] for q in t[:i + 1]])
    if len(x) < 3:
        return np.nan
    d = [float(np.interp(q["bl14_drive_um"], y[::-1], x[::-1])) - q["l2_deg"] for q in fb
         if y.min() <= q["bl14_drive_um"] <= y.max() and q["l2_deg"] <= x[-1]]
    return float(np.median(d)) if d else np.nan


def main():
    probe, twin = sys.argv[1], sys.argv[2]
    point = json.loads((REPO / "data" / probe / "probe.json").read_text())["rows"][0]["point"]
    fb, tw = load(probe, point), load(twin, point)
    tw_by_key = {(q["run"], q["step"]): q for q in tw.values()}
    runs = defaultdict(list)
    for q in fb.values():
        runs[q["run"]].append(q)
    res, lines = {}, [f"{probe} vs {twin} (point {point}); transmission = median over the run's steps"]
    lines.append("run    n  lost  L2 peak fb (twin)  shift  curve   " + " ".join(f"{e:>7s}" for e in ELES))
    for run in sorted(runs):
        qs = sorted(runs[run], key=lambda q: q["step"])
        ts = [tw_by_key.get((q["run"], q["step"])) for q in qs]
        pk_fb = peak([q["l2_deg"] for q in qs], [q["bl14_drive_um"] for q in qs])
        pk_tw = peak([t["l2_deg"] for t in ts if t], [t["bl14_drive_um"] for t in ts if t])
        lost = [q["idx"] for q in qs if q["trans"]["XTCAVF"] == 0.0]
        tr = {e: float(np.nanmedian([q["trans"][e] for q in qs])) for e in ELES}
        tr_tw = {e: float(np.nanmedian([t["trans"][e] for t in ts if t])) for e in ELES}
        res[run] = {"n": len(qs), "lost_rows": lost, "l2_peak_fb_deg": pk_fb, "l2_peak_twin_deg": pk_tw,
                    "l2_peak_shift_deg": pk_fb[0] - pk_tw[0], "l2_curve_shift_deg": l2_shift(qs, [t for t in ts if t]),
                    "transmission_fb": tr, "transmission_twin": tr_tw,
                    "bl11_um_fb": float(np.nanmedian([q["bl11_total_um"] for q in qs])),
                    "bl11_um_twin": float(np.nanmedian([t["bl11_total_um"] for t in ts if t])),
                    "bl14_drive_min_um_fb": float(np.nanmin([q["bl14_drive_um"] for q in qs])),
                    "bl14_drive_min_um_twin": float(np.nanmin([t["bl14_drive_um"] for t in ts if t])),
                    "ebc20_MeV_fb": float(np.nanmedian([q["ebc20_MeV"] for q in qs])),
                    "ebc20_MeV_twin": float(np.nanmedian([t["ebc20_MeV"] for t in ts if t]))}
        r = res[run]
        lines.append(f"{run} {r['n']:3d} {len(lost):4d}  {pk_fb[0]:7.2f}{'*' if pk_fb[1] == 'edge' else ' '}"
                     f" ({pk_tw[0]:7.2f}{'*' if pk_tw[1] == 'edge' else ' '}) {r['l2_peak_shift_deg']:+6.2f}"
                     f" {r['l2_curve_shift_deg']:+6.2f}   "
                     + " ".join(f"{tr[e]:7.3f}" for e in ELES))
    allq = list(fb.values())
    tot = {e: float(np.nanmedian([q["trans"][e] for q in allq])) for e in ELES}
    tot_tw = {e: float(np.nanmedian([t["trans"][e] for t in tw.values()])) for e in ELES}
    fmt = lambda v: "      -" if np.isnan(v) else f"{v:7.3f}"  # noqa: E731
    lines.append("all  " + f"{len(allq):4d} {sum(len(r['lost_rows']) for r in res.values()):4d}" + " " * 43
                 + " ".join(fmt(tot[e]) for e in ELES))
    lines.append("twin " + f"{len(tw):4d}" + " " * 48 + " ".join(fmt(tot_tw[e]) for e in ELES))
    lines.append("* = minimum at the scan edge (no vertex). shift = peak fb - peak twin; curve = L2 shift mapping the fb "
                 "BL14888 drive sigma_z curve onto the twin's. Lost = no beam at XTCAVF. - = not recorded.")
    lines.append("BL14888 drive sigma_z min (um), BL11356 sigma_z median (um), BEGBC20 energy (MeV); fb / twin:")
    for run, r in sorted(res.items()):
        lines.append(f"  {run}: {r['bl14_drive_min_um_fb']:6.1f} / {r['bl14_drive_min_um_twin']:6.1f}   "
                     f"{r['bl11_um_fb']:6.1f} / {r['bl11_um_twin']:6.1f}   "
                     f"{r['ebc20_MeV_fb']:8.1f} / {r['ebc20_MeV_twin']:8.1f}")
    # does the loss follow BC14 compression? XTCAVF transmission of fb vs twin rows at matched BL14888 drive sigma_z
    lines.append("XTCAVF transmission by BL14888 drive sigma_z bin (median; n): fb | twin")
    for lo, hi in ((0, 40), (40, 70), (70, 100), (100, 140), (140, 250)):
        a = [q["trans"]["XTCAVF"] for q in allq if lo <= q["bl14_drive_um"] < hi]
        b = [t["trans"]["XTCAVF"] for t in tw.values() if lo <= t["bl14_drive_um"] < hi]
        lines.append(f"  {lo:3d}-{hi:3d} um: {np.median(a) if a else np.nan:6.3f} ({len(a):3d}) | "
                     f"{np.median(b) if b else np.nan:6.3f} ({len(b):3d})")
    out = REPO / "results/stageG/identifiability" / f"energyfb_analysis_{probe}"
    out.with_suffix(".json").write_text(json.dumps({"probe": probe, "twin": twin, "point": point, "runs": res,
                                                    "transmission_all_fb": tot, "transmission_all_twin": tot_tw},
                                                   indent=1))
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
