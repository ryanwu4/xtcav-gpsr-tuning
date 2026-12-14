"""Bmad check for the December slice-BPM test (Ryan 12-03): does a collimated energy slice reach MFFF as the same
particles do in the full beam? The slice BPM cuts slices with the BC20 notch / jaw (CN2069, CX2085), which sit after
B1LE and before B2LE and all six sextupoles, so a slice crosses the rest of BC20 at low charge (weak CSR). The
surrogate instead bins the full beam by energy. Per row (one fitted state, one mover setting):

  1. the row tracked as its probe tracks it (injector_campaign.bmad_task: Bmad 20261023, cavity feedback, 320 CSR
     bins, ISR fluctuations off, 50k particles), with CN2069 added to the saved points;
  2. from the same Tao (the feedback's final lattice), the BEGBC20 beam re-tracked to MFFF:
       full        no collimation (must reproduce step 1's MFFF beam; also gives each particle's x at CN2069)
       slice_k     window k of NSLICE equal-charge windows in x at CN2069 (both bunches), via trackBeam's
                   allCollimatorRules (particles outside the window removed at CN2069; the jaw's 0.4 m to CX2085
                   is ignored; no collimator wakes in Bmad)
       drive, witness   one bunch kept (the "bunch BPM"), cut at the x between the bunches that misassigns the
                   least charge
The windows are set from the full re-track's CN2069 beam, which the movers (downstream) do not change.
Rows: the base row of a probe (run, step) and every mover axis at +-h.

  python scripts/stageG_slicebpm_collimator.py make --probe s2e_efb_probe_E331_nolatent_norowcorr_r2_cont \\
      --run 16021 --step 37 --name s2e_slicebpm_E331_2026-12-03
  scripts/stageG_slicebpm_collimator_run.sh s2e_slicebpm_E331_2026-12-03     (clean env, campaign flock)
-> data/<name>/sample_<idx>.json + _MFFF / _XTCAVF.h5 (step 1),
   slices/<idx>/{windows.json, <window>_{MFFF,XTCAVF}.h5, cn2069_x.npy}; XTCAVF beams feed the shared Cheetah path
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

XG = Path(__file__).resolve().parents[1]
MOVERS = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset",
          "S1ER_xOffset", "S1ER_yOffset"]
LINAC_ID = 3_100_000
NSLICE = 8
FAR = 1.0  # m, beyond any aperture


def make(a):
    src, out = XG / "data" / a.probe, XG / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    probe = json.loads((src / "probe.json").read_text())
    man = {r["idx"]: r for r in json.loads((src / "manifest.json").read_text())}
    hit = [r for r in probe["rows"] if r["run"] == a.run and r["step"] == a.step
           and (a.point is None or r.get("point") == a.point)]
    if len(hit) != 1:
        sys.exit(f"{len(hit)} probe rows for run {a.run} step {a.step} point {a.point} (a probe of several points needs --point)")
    base = man[hit[0]["idx"]]
    rows = []

    def add(key, sign):
        kn = dict(base["knobs"])
        if key is not None:
            kn[key] = float(base["knobs"][key]) + sign * a.h_um * 1e-6
        rows.append({**{k: v for k, v in base.items() if k not in ("idx", "knobs", "linac_id")}, "idx": len(rows),
                     "knobs": kn, "linac_id": LINAC_ID, "linac_region": "slicebpm", "base": f"{a.probe} idx {base['idx']}",
                     "jacobian_delta": "centre" if key is None else f"{key}{'-' if sign < 0 else '+'}{a.h_um:g}um",
                     "delta_key": key, "delta_sign": sign, "delta_um": 0.0 if key is None else a.h_um})
    add(None, 0)
    for k in MOVERS:
        for s in (-1, +1):
            add(k, s)
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    pts = list(cfg.get("treaty_points", []))
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers,
                "treaty_points": pts + ([] if "CN2069" in pts else ["CN2069"])})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_slicebpm_collimator.py make (xtcav-gpsr-tuning): collimated slices vs full beam at one fitted state\n"
        f"# ({a.probe}, run {a.run} step {a.step}), every mover axis +-{a.h_um:g} um; set-up as that probe, CN2069 saved\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "slicebpm.json").write_text(json.dumps({"probe": a.probe, "point": hit[0].get("point"), "probe_idx": base["idx"], "run": a.run,
                                                   "step": a.step, "movers": MOVERS, "h_um": a.h_um, "nslice": NSLICE,
                                                   "base_movers_m": {k: base["knobs"][k] for k in MOVERS}}, indent=1))
    (out / "l0af_reference.json").write_text((src / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    for d in sorted((src / "beams").iterdir()):
        if d.is_dir():
            (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True)
    print(f"{out}: {len(rows)} rows (base = probe idx {base['idx']}), h {a.h_um:g} um, {a.workers} workers")


def windows(x, w, is_drive):
    """NSLICE equal-charge windows over both bunches, and the bunch cut (least charge on the wrong side)."""
    o = np.argsort(x)
    xs, cw = x[o], np.cumsum(w[o]) / w.sum()
    edges = [float(xs[np.searchsorted(cw, k / NSLICE)]) for k in range(1, NSLICE)]
    lo, hi = [-FAR] + edges, edges + [FAR]
    out = {f"slice_{k}": (lo[k], hi[k]) for k in range(NSLICE)}
    drive_low = np.median(x[is_drive]) < np.median(x[~is_drive])
    d_sorted = is_drive[o] if drive_low else ~is_drive[o]          # the bunch on the low-x side
    wo = w[o]
    # cut after position i: wrong = (other bunch below) + (low bunch above)
    wrong = np.cumsum(np.where(d_sorted, 0.0, wo)) + (wo[d_sorted].sum() - np.cumsum(np.where(d_sorted, wo, 0.0)))
    i = int(np.argmin(wrong))
    cut = float(0.5 * (xs[i] + xs[min(i + 1, len(xs) - 1)]))
    low, high = (-FAR, cut), (cut, FAR)
    out["drive"], out["witness"] = (low, high) if drive_low else (high, low)
    return out, {"cut_m": cut, "misassigned_frac": float(wrong[i] / w.sum()), "drive_low_x": bool(drive_low)}


def rules(win):
    lo, hi = win
    return [r for r in ([-FAR, lo] if lo > -FAR else None, [hi, FAR] if hi < FAR else None) if r]


def task(args):
    """Track the row as the campaign does, then re-track its BEGBC20 beam per window in the same Tao."""
    row, ref, ref_info = args
    from twobunch_s2e_rl.datagen import injector_campaign as ic
    import FACET2_S2E as qs
    discard = ic._discard_tao
    ic._discard_tao = lambda: None                    # keep the feedback's final lattice for the re-tracks
    out = Path(ic._CFG["output_dir"])
    d = out / "slices" / f"{row['idx']:05d}"
    d.mkdir(parents=True, exist_ok=True)
    log = {"idx": row["idx"], "jacobian_delta": row["jacobian_delta"]}
    try:
        idx, ok, wall = ic.bmad_task((row, ref, ref_info))
        log["full_track_ok"], log["full_track_s"] = bool(ok), wall
        if not ok:
            raise RuntimeError("full track failed (see sample json)")
        tao, root = ic._TAO, ic.facet2_root()
        start = d / "BEGBC20.h5"                      # the final pass's start beam, as track() writes it
        qs.writeBeam(qs.getBeamAtElement(tao, "BEGBC20", tToZ=False), str(start))

        def retrack(rule, name):
            """Track the BEGBC20 beam to XTCAVF (where the shared Cheetah path starts), saving MFFF and XTCAVF."""
            tao.cmd(f"set beam_init position_file={start}")
            tao.cmd("reinit beam")
            t0 = time.perf_counter()
            qs.trackBeam(tao, str(root), trackStart="BEGBC20", trackEnd="XTCAVF", allCollimatorRules=rule,
                         autoLoadActiveFile=False)
            for ele in ("MFFF", "XTCAVF"):
                P = qs.getBeamAtElement(tao, ele)
                P.write(str(d / f"{name}_{ele}.h5"))
            return P, time.perf_counter() - t0

        P, s = retrack(None, "full")
        Pc = qs.getBeamAtElement(tao, "CN2069", tToZ=False)
        wts = np.unique(Pc.weight)
        is_drive = Pc.weight == wts[-1]
        win, cut = windows(np.asarray(Pc.x), np.asarray(Pc.weight, float), is_drive)
        np.save(d / "cn2069_x.npy", np.stack([Pc.x, is_drive.astype(float)]))
        log.update({"n_cn2069": len(Pc.x), "n_xtcavf_full": len(P.x), "full_s": s, "windows_m": win, **cut,
                    "re_tracks": {}})
        for name, wdw in win.items():
            Pw, s = retrack(rules(wdw), name)
            log["re_tracks"][name] = {"n": len(Pw.x), "charge_nC": float(Pw.charge) * 1e9, "s": s}
        log["ok"] = True
    except Exception:
        log["ok"], log["error"] = False, traceback.format_exc()
    finally:
        ic._discard_tao = discard
        discard()
    (d / "windows.json").write_text(json.dumps(log, indent=1, default=float))
    return row["idx"], log["ok"]


def run(a):
    import multiprocessing
    from twobunch_s2e_rl.datagen import injector_campaign as ic
    from twobunch_s2e_rl.sim import injector as sim_inj
    out = XG / "data" / a.name
    cfg = ic.load_cfg(out / "config.yaml")
    rows = json.loads((out / "manifest.json").read_text())
    todo = [r for r in rows if not json.loads((out / "slices" / f"{r['idx']:05d}" / "windows.json").read_text()
                                              if (out / "slices" / f"{r['idx']:05d}" / "windows.json").exists()
                                              else '{"ok": false}')["ok"]]
    ref = sim_inj.pin_l0af_reference(out / "l0af_reference.json", out / "l0af_autophase")
    ic._init_worker(cfg)
    golden = ic.injector_golden(ic.resolve_sweep_set(cfg["injector_sweep_set"])[0])
    ref_info = json.loads((ic._beam_dir(golden, ref) / "injector_info.json").read_text())
    for r in todo:
        if not (ic._beam_dir(r["injector"], ref) / "injector_info.json").exists():
            sys.exit(f"row {r['idx']}: injector beam not cached")
    workers = a.workers or int(cfg.get("n_workers", 34))
    print(f"[{a.name}] {len(rows)} rows, {len(todo)} to run, {workers} workers", flush=True)
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=ic._init_worker, initargs=(cfg,), maxtasksperchild=1) as pool:
        for n, (idx, ok) in enumerate(pool.imap_unordered(task, [(r, ref, ref_info) for r in todo]), 1):
            print(f"  [{n}/{len(todo)}] idx={idx:05d} {'ok' if ok else 'FAIL'} | "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    print(f"Done: {(time.perf_counter() - t0) / 3600:.2f} h. Output: {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--probe", required=True)
    m.add_argument("--run", required=True)
    m.add_argument("--step", type=int, required=True)
    m.add_argument("--point", default=None, help="the probe's point (a probe of several fitted states)")
    m.add_argument("--name", required=True)
    m.add_argument("--h-um", type=float, default=200.0)
    m.add_argument("--workers", type=int, default=17)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else run(a)


if __name__ == "__main__":
    main()
