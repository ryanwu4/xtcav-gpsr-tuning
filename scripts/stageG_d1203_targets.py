"""DTOTR2 fit targets of the 2026-12-03 beam from the deploy step records (Ryan's 12-04 interview, docs/stageG_log.md).

Steps: valid records 14:00-22:50, minus the klystron tests (18:10-19:00), the L3 magnet trouble (16:50-17:05) and
[-5, +10] min about each XTCAV rephase / calibration in the shift log (16:00, 17:00, 17:35, 18:52, 19:46), and steps
with the L1 readback below -27.0 deg (surrogate L1 box -27.5). Blocks of 30 min from 14:00 (one L1 + one L2 offset
each in the fit); blocks k % 5 == 2 are held out whole. In each fitted block STEPS_PER_BLOCK steps are picked by
farthest-point sampling in (L1, L2, time); in a held-out block HELD_PER_BLOCK.

Frames: the records' hand crops (the April DAQ hand crop, sensor pixels) with the deploy's noise processing
(twobunch_deploy.screen.process: background S3 125214, hot pixels > 1000 -> 3x3 median, < 35 -> 0), fixed-pattern
artifacts repaired as targets_real, dead frames (< 0.2 x median counts) dropped, then resampled from today's
31.22 um pixel (camera RESOLUTION; the streak calibration used it) to the fit grid's 30.5 um, COM-anchored and
cropped (targets_real.anchor_and_crop). Streaked: tag '+' / '-' not dropped, within +-0.2 deg of the step's median
TCAV phase (widen to 0.3 if < 5), x rms >= 0.5 x the step's median (a few '+' frames per step are unstreaked). Off: tag 'off' not dropped with the deploy's per-frame x rms < 0.6 mm (the
toggler's 'off' keeps ~19 MV in the cavity, out of time; partly kicked frames have x rms 0.7-6 mm). No row
correction (Ryan 11-25). Slot order (plus, neg) = TCAV +90 / -90 (canonical camera frame, as the DAQ targets).

  PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python scripts/stageG_d1203_targets.py [--workers 24]
-> results/stageG/d1203/{selection.json, targets/<block>.npz, machine_config/<block>.json, jitter_slopes.json}

Another day / window (12-04: the re-anchor at the start of a block, scripts/stageG_d1203_reanchor.py): --rec DIR (the
day's deploy step records), --background FILE (default: the one the records name, under --rec's parent), --t0 / --t1
HH:MM[:SS] (a custom window drops the 12-03 exclusion and rephase windows; --exclude / --rephase add new ones),
--one-block NAME (every eligible step in the window is one fitted block, up to --max-steps of them, --pick spread |
first | last), --out DIR. Warnings against 12-03: the per-sign jitter slopes (streak calibration; > 5 % off is a flag) and
every magnet / slow PV of the chosen steps outside 12-03's range (median +- max(0.1 %, the 12-03 5-95 % spread)).
  ... stageG_d1203_targets.py --rec ../facet2-twobunch-rl-deploy/data/srv01/2026-12-04_S1 --t0 18:00 --t1 18:20 \
        --one-block N00 --out results/stageG/d1203/reanchor_1204
"""
import argparse
import json
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from xtcav_gpsr_tuning.screen import NX, NY, PIXEL_UM, image_zlobe_split
from xtcav_gpsr_tuning.targets_real import _tv, anchor_and_crop, camera_artifact_map, repair_frame

REPO = Path(__file__).resolve().parents[1]
REC = Path("/home/rwu4/photoinjector-rl/facet2-twobunch-rl-deploy/data/srv01/2026-12-03_S5")
BACKGROUND = REC.parent / "2026-12-03_S3" / "background_125214.npz"
OUT = REPO / "results" / "stageG" / "d1203"
RES_UM = 31.22                     # camera RESOLUTION all day (checked per step)
HOT_PIXEL, THRESHOLD = 1000, 35    # twobunch_deploy.screen
OFF_XRMS_M = 0.6e-3                # twobunch_deploy (cec49a4): off frames for the reference
T0 = "14:00:00"
END = "22:50:00"
EXCLUDE = [("18:10:00", "19:00:00"), ("16:50:00", "17:05:00")]
REPHASE = ["16:00:00", "17:00:00", "17:35:00", "18:52:00", "19:46:00"]
REC_1203 = REC                     # the 12-03 records: reference for the set-up / streak warnings
JITTER_1203 = {"+": -952.6, "-": 937.3}   # um/deg, median over the 127 chosen 12-03 steps (jitter_slopes.json)
L1_MIN = -27.0
BLOCK_S = 1800
STEPS_PER_BLOCK, HELD_PER_BLOCK = 9, 6
L2_PIVOT_PDES = -45.0              # scan values = PDES - pivot (machine deg); the fit's l2_ref = model L2 at the pivot
PHASE_WIN, WIDEN, MIN_SHOTS = 0.2, 0.3, 5
MIN_STREAK_FRAC = 0.5            # targets_real.build_targets min_streak_frac: drop +/- frames the TCAV did not streak


def sec(hms):
    h, m, s = (int(x) for x in (hms + ":00" if hms.count(":") == 1 else hms).split(":"))
    return 3600 * h + 60 * m + s


def med(d, group, key):
    v = ((d.get(group) or {}).get(key) or {}).get("median")
    return float("nan") if v is None else float(v)


def survey():
    rows = []
    for f in sorted(REC.glob("step_*.json")):
        d = json.loads(f.read_text())
        hms = f.stem.split("_")[1]
        t = 3600 * int(hms[:2]) + 60 * int(hms[2:4]) + int(hms[4:6])
        l1 = 0.5 * (med(d, "phases", "KLYS:LI11:11:FB:FAST_PACTBR") + med(d, "phases", "KLYS:LI11:21:FB:FAST_PACTBR"))
        rows.append({"name": f.stem, "t": t, "valid": bool(d.get("valid")), "L1": l1,
                     "L2_pdes": med(d, "phases", "LI12:SBST:1:PDES"), "res": float(d["camera"]["RESOLUTION"]),
                     "spacing_um": (d.get("reading") or {}).get("spacing_um"),
                     "drive_sigma_z_um": (d.get("reading") or {}).get("drive_sigma_z_um"),
                     "bc11": med(d, "drift", "BLEN:LI11:359:BRAWBR"), "bc14": med(d, "drift", "BLEN:LI14:888:BRAWBR")})
    return rows


def eligible(r):
    t = r["t"]
    if not (r["valid"] and sec(T0) <= t < sec(END) and np.isfinite(r["L1"]) and np.isfinite(r["L2_pdes"])):
        return False
    if any(sec(a) <= t < sec(b) for a, b in EXCLUDE) or any(sec(p) - 300 <= t < sec(p) + 600 for p in REPHASE):
        return False
    return r["L1"] >= L1_MIN and abs(r["res"] - RES_UM) < 1e-6


def farthest(rows, k):
    if len(rows) <= k:
        return list(range(len(rows)))
    X = np.array([[r["L1"] / 0.5, r["L2_pdes"] / 0.5, r["t"] / 600.0] for r in rows])
    c = np.median(X, 0)
    pick = [int(np.argmin(((X - c) ** 2).sum(1)))]
    d = ((X - X[pick[0]]) ** 2).sum(1)
    while len(pick) < k:
        j = int(np.argmax(d))
        pick.append(j)
        d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    return sorted(pick)


def process(crop, bg):
    data = crop.astype(float) - bg
    data = np.where(data > HOT_PIXEL, ndimage.median_filter(data, size=3), data)
    return np.where(data < THRESHOLD, 0.0, data)


def resample(frame):
    """31.22 um camera pixels -> the fit grid's PIXEL_UM (both axes); counts kept."""
    z = ndimage.zoom(frame, RES_UM / PIXEL_UM, order=1)
    s = z.sum()
    return z * (frame.sum() / s) if s > 0 else z


def pick_phase(ph, idx):
    if idx.size == 0:
        return idx
    m = float(np.median(ph[idx]))
    for w in (PHASE_WIN, WIDEN):
        keep = idx[np.abs(ph[idx] - m) <= w]
        if keep.size >= MIN_SHOTS:
            return keep
    return keep


_BG = _BAD = _FLOOR = None


def _init(bad, floor, rec=None, background=None):
    global _BG, _BAD, _FLOOR, REC, BACKGROUND
    if rec is not None:
        REC, BACKGROUND = Path(rec), Path(background)
    _BG, _BAD, _FLOOR = np.load(BACKGROUND)["background"].astype(float), bad, floor


def frames_of(name, which):
    z = np.load(REC / f"{name}.npz")
    d = json.loads((REC / f"{name}.json").read_text())
    tag, drop, ph = z["tag"], z["drop"], z["phase"]
    xr = np.array([np.nan if v is None else v for v in d["per_frame"]["x_rms"]], float)
    idx = {"+": pick_phase(ph, np.where((tag == "+") & ~drop)[0]),
           "-": pick_phase(ph, np.where((tag == "-") & ~drop)[0]),
           "off": np.where((tag == "off") & ~drop & (xr < OFF_XRMS_M))[0]}[which]
    return z["crops"], idx, ph


def one_step(name):
    out = {"name": name}
    for which in ("+", "-", "off"):
        crops, idx, ph = frames_of(name, which)
        fr, used = [], []
        for i in idx:
            f = process(crops[i], _BG)
            if f.sum() > _FLOOR:
                fr.append(resample(repair_frame(f, _BAD)))
                used.append(i)
        if which != "off" and fr:      # unstreaked frames tagged +/- (x rms 7-13 px vs 30-60 in the evening)
            w = np.array([np.sqrt((p * (np.arange(len(p)) - (p * np.arange(len(p))).sum() / p.sum()) ** 2).sum() / p.sum())
                          for p in (f.sum(0) for f in fr)])
            keep = w >= MIN_STREAK_FRAC * np.median(w)
            out[f"n_unstreaked_{which}"] = int((~keep).sum())
            fr, used = [f for f, k in zip(fr, keep) if k], [i for i, k in zip(used, keep) if k]
        out[which] = {"n": len(fr)}
        if not fr:
            continue
        a = anchor_and_crop(np.stack(fr))
        mean = a.mean(0)
        out[which]["image"] = (mean / mean.sum()).numpy()
        out[which]["split"] = float(image_zlobe_split(mean.unsqueeze(0))[0])
        if a.shape[0] >= 2:
            ha, hb = a[0::2].mean(0), a[1::2].mean(0)
            out[which]["floor"] = 0.5 * _tv(ha / ha.sum(), hb / hb.sum())
        if which != "off":       # jitter slope: x centroid (um, camera frame) vs TCAV phase readback (deg)
            cx = np.array([(f.sum(0) * np.arange(f.shape[1])).sum() / f.sum() for f in fr]) * PIXEL_UM
            p = ph[np.array(used)]
            if len(cx) >= 5 and np.ptp(p) > 0:
                out[which]["jitter_um_per_deg"] = float(np.polyfit(p, cx, 1)[0])
    return out


def artifact_map(names):
    rng = np.random.default_rng(0)
    bg = np.load(BACKGROUND)["background"].astype(float)
    stack = []
    for n in rng.choice(names, min(20, len(names)), replace=False):
        z = np.load(REC / f"{n}.npz")
        for i in rng.choice(len(z["tag"]), 8, replace=False):
            stack.append(process(z["crops"][i], bg))
    stack = [f for f in stack if f.sum() > 0]
    return camera_artifact_map(np.stack(stack)), float(np.median([f.sum() for f in stack]))


def rel(path):
    """A path as selection.json stores it: relative to the repo when inside it."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(Path(path).resolve())


def _numeric(d, groups):
    out = {}
    for g in groups:
        for k, v in (d.get(g) or {}).items():
            if isinstance(v, dict):
                v = v.get("median")
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v > -9999 and v != -800:            # sentinels (station off, no reading)
                out[f"{g}:{k}"] = v
    return out


def setup_warnings(names):
    """The chosen steps' magnets and slow PVs against 12-03's (14:00-22:50 valid records): flagged when outside the
    12-03 median +- max(0.1 % of it, its 5-95 % spread); also returned for the log."""
    ref = {}
    for f in sorted(REC_1203.glob("step_*.json")):
        hms = f.stem.split("_")[1]
        t = 3600 * int(hms[:2]) + 60 * int(hms[2:4]) + int(hms[4:6])
        if not sec("14:00:00") <= t < sec("22:50:00"):
            continue
        d = json.loads(f.read_text())
        if d.get("valid"):
            for k, v in _numeric(d, ("magnets", "slow")).items():
                ref.setdefault(k, []).append(v)
    new = {}
    for n in names:
        for k, v in _numeric(json.loads((REC / f"{n}.json").read_text()), ("magnets", "slow")).items():
            new.setdefault(k, []).append(v)
    flags = []
    for k, v in sorted(new.items()):
        if k not in ref:
            flags.append((k, float(np.median(v)), None, None))
            continue
        r = np.asarray(ref[k])
        m, spread = float(np.median(r)), float(np.percentile(r, 95) - np.percentile(r, 5))
        tol = max(1e-3 * abs(m), spread, 1e-9)
        if abs(float(np.median(v)) - m) > tol:
            flags.append((k, float(np.median(v)), m, tol))
    for k in sorted(set(ref) - set(new)):
        flags.append((k, None, float(np.median(ref[k])), None))
    return flags


def main():
    global REC, BACKGROUND, OUT, T0, END, EXCLUDE, REPHASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rec", default=None, help="deploy step-record folder (default: 12-03 S5)")
    ap.add_argument("--background", default=None, help="camera background npz (default: the one the records name)")
    ap.add_argument("--t0", default=None, help="window start HH:MM[:SS] (default 14:00 with 12-03's exclusions)")
    ap.add_argument("--t1", default=None, help="window end HH:MM[:SS] (default 22:50)")
    ap.add_argument("--exclude", nargs=2, action="append", default=None, metavar=("FROM", "TO"))
    ap.add_argument("--rephase", action="append", default=None, metavar="HH:MM", help="XTCAV rephase / calibration time")
    ap.add_argument("--one-block", default=None, metavar="NAME", help="the window's steps as one fitted block NAME")
    ap.add_argument("--max-steps", type=int, default=6, help="--one-block: at most this many steps")
    ap.add_argument("--pick", choices=["spread", "first", "last"], default="spread",
                    help="--one-block: farthest-point spread in (L1, L2, time), or the first / last steps")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.rec:
        REC = Path(a.rec).resolve()
    if a.background:
        BACKGROUND = Path(a.background).resolve()
    elif a.rec:                        # the background the records name, under the local copy of the srv01 data folder
        first = json.loads(next(iter(sorted(REC.glob("step_*.json")))).read_text())
        bg = Path(first["background"])
        BACKGROUND = REC.parent / bg.parent.name / bg.name
    if a.out:
        OUT = Path(a.out).resolve()
    if a.t0 or a.t1:                   # a custom window: none of 12-03's exclusion / rephase windows
        T0, END, EXCLUDE, REPHASE = a.t0 or T0, a.t1 or END, [], []
    if a.exclude is not None:
        EXCLUDE = [tuple(e) for e in a.exclude]
    if a.rephase is not None:
        REPHASE = list(a.rephase)
    print(f"records {REC}, background {BACKGROUND}, window {T0}-{END}, excluded {EXCLUDE}, rephases {REPHASE}, "
          f"out {OUT}", flush=True)
    rows = survey()
    ok = [r for r in rows if eligible(r)]
    n_res = sum(1 for r in rows if r["valid"] and sec(T0) <= r["t"] < sec(END) and abs(r["res"] - RES_UM) >= 1e-6)
    if n_res:
        print(f"WARNING: {n_res} valid records in the window have a camera RESOLUTION other than {RES_UM} um (dropped)")
    blocks = {}
    for r in ok:
        blocks.setdefault(0 if a.one_block else (r["t"] - sec(T0)) // BLOCK_S, []).append(r)
    chosen = []
    for k, rr in sorted(blocks.items()):
        held = (k % 5 == 2) and not a.one_block
        if a.one_block and a.pick != "spread":
            pick = range(min(a.max_steps, len(rr))) if a.pick == "first" else range(max(0, len(rr) - a.max_steps), len(rr))
        else:
            pick = farthest(rr, a.max_steps if a.one_block else HELD_PER_BLOCK if held else STEPS_PER_BLOCK)
        for j in pick:
            chosen.append({**rr[j], "block": int(k), "heldout": held})
    print(f"{len(rows)} records, {len(ok)} eligible, {len(blocks)} blocks; chosen {len(chosen)} "
          f"({sum(not c['heldout'] for c in chosen)} fitted, {sum(c['heldout'] for c in chosen)} held out)", flush=True)
    bad, ref = artifact_map([r["name"] for r in ok])
    floor = 0.2 * ref
    print(f"artifact pixels {int(bad.sum())}, dead-frame floor {floor:.3g} counts", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(bad, floor, str(REC), str(BACKGROUND))) as pool:
        res = dict(zip([c["name"] for c in chosen], pool.map(one_step, [c["name"] for c in chosen])))
    (OUT / "targets").mkdir(parents=True, exist_ok=True)
    (OUT / "machine_config").mkdir(parents=True, exist_ok=True)
    sel, slopes = [], {"+": [], "-": []}
    for k in sorted({c["block"] for c in chosen}):
        cc = [c for c in chosen if c["block"] == k]
        cc = [c for c in cc if res[c["name"]]["+"]["n"] >= MIN_SHOTS and res[c["name"]]["-"]["n"] >= MIN_SHOTS]
        if not cc:
            continue
        n = len(cc)
        imgs, splits, floors = np.zeros((n, 2, NY, NX)), np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        off, off_fl, n_shots, n_off = np.zeros((n, NY, NX)), np.full(n, np.nan), np.zeros((n, 2), int), np.zeros(n, int)
        for i, c in enumerate(cc):
            r = res[c["name"]]
            for g, s in enumerate(("+", "-")):
                imgs[i, g], splits[i, g] = r[s]["image"], r[s]["split"]
                floors[i, g], n_shots[i, g] = r[s].get("floor", np.nan), r[s]["n"]
                if "jitter_um_per_deg" in r[s]:
                    slopes[s].append(r[s]["jitter_um_per_deg"])
            n_off[i] = r["off"]["n"]
            if r["off"]["n"]:
                off[i], off_fl[i] = r["off"]["image"], r["off"].get("floor", np.nan)
        name = a.one_block or f"B{k:02d}"
        scan = np.array([c["L2_pdes"] for c in cc]) - L2_PIVOT_PDES
        l1 = np.array([c["L1"] for c in cc])
        prov = {"source": str(REC), "steps": [c["name"] for c in cc], "background": str(BACKGROUND),
                "min_streak_frac": MIN_STREAK_FRAC,
                "n_unstreaked_dropped": [[res[c["name"]].get(f"n_unstreaked_{s}", 0) for s in ("+", "-")] for c in cc],
                "camera_resolution_um": RES_UM, "grid_pixel_um": PIXEL_UM, "off_xrms_max_m": OFF_XRMS_M,
                "row_distortion_correction": "none", "orientation": "canonical camera frame; rows=y/energy, plus=TCAV +90",
                "built": datetime.now().isoformat(timespec="seconds")}
        np.savez_compressed(OUT / "targets" / f"{name}.npz", images=imgs, splits=splits, floors_tv=floors,
                            off_images=off, off_floors_tv=off_fl, mask=np.ones((NY, NX)), n_shots=n_shots, n_off=n_off,
                            steps=np.arange(n), scan_vals_deg=scan, l1_readback_deg=l1,
                            provenance=np.array(json.dumps(prov)))
        mc = {"dataset": f"D1203_{name}", "L1_anchor_deg": float(np.median(l1)),
              "L1_delta_per_step_deg": (l1 - np.median(l1)).tolist(), "L2_scan_vals_deg": scan.tolist(),
              "L2_pivot_pdes_deg": L2_PIVOT_PDES, "B5D36GeVc": 10.0}
        (OUT / "machine_config" / f"{name}.json").write_text(json.dumps(mc, indent=1))
        sel.append({"run": name, "block": int(k), "heldout": bool(cc[0]["heldout"]),
                    "t_start": f"{(sec(T0) + k * BLOCK_S) // 3600:02d}:{(sec(T0) + k * BLOCK_S) % 3600 // 60:02d}",
                    "targets": rel(OUT / "targets" / f"{name}.npz"),
                    "machine_config": str(OUT / "machine_config" / f"{name}.json"),
                    "steps": [{k2: c[k2] for k2 in ("name", "L1", "L2_pdes", "spacing_um", "drive_sigma_z_um", "bc11", "bc14")}
                              | {"n_plus": int(n_shots[i, 0]), "n_neg": int(n_shots[i, 1]), "n_off": int(n_off[i]),
                                 "floor_plus": floors[i, 0], "floor_neg": floors[i, 1], "floor_off": off_fl[i]}
                              for i, c in enumerate(cc)]})
        print(f"{name} {sel[-1]['t_start']} {'held out' if sel[-1]['heldout'] else 'fitted  '} {n:2d} steps  "
              f"L1 {l1.min():6.2f}..{l1.max():6.2f}  PDES {scan.min() + L2_PIVOT_PDES:6.2f}..{scan.max() + L2_PIVOT_PDES:6.2f}  "
              f"n+ {n_shots[:, 0].min()}-{n_shots[:, 0].max()} n- {n_shots[:, 1].min()}-{n_shots[:, 1].max()} "
              f"off {n_off.min()}-{n_off.max()}  floors {np.nanmedian(floors):.3f} off {np.nanmedian(off_fl):.3f}", flush=True)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1, default=float))
    js = {s: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
              "n": len(v)} for s, v in slopes.items() if v}
    (OUT / "jitter_slopes.json").write_text(json.dumps(js, indent=1))
    print("jitter slope (camera x centroid vs TCAV phase, um/deg):", js, flush=True)
    for s, v in js.items():            # the streak calibration against 12-03's (same sign convention: camera frame)
        ratio = v["median"] / JITTER_1203[s]
        se = 1.2533 * float(np.std(slopes[s])) / np.sqrt(len(slopes[s])) / abs(JITTER_1203[s])   # of the median, as a ratio
        flag = abs(ratio - 1) > 0.05 and abs(ratio - 1) > 2 * se
        print(f"{'WARNING: ' if flag else ''}jitter slope {s}: {v['median']:+.1f} um/deg against 12-03 "
              f"{JITTER_1203[s]:+.1f} (ratio {ratio:.3f} +- {se:.3f}, {v['n']} steps; flagged when > 5 % and > 2 standard "
              f"errors off: the streak calibration changed)", flush=True)
    flags = setup_warnings([c["name"] for c in chosen])
    for k, v, m, tol in flags:
        print(f"WARNING: {k} = {v} against 12-03 {m}" + (f" (tolerance {tol:.3g})" if tol is not None else
                                                        " (missing on one day)"), flush=True)
    print(f"set-up against 12-03: {len(flags)} magnet / slow PVs outside 12-03's range", flush=True)


if __name__ == "__main__":
    main()
