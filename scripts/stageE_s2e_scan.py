"""Stage E: FACET2-S2E Tier-1 scans of the E331 runs with the regenerated 2.15 nC injector beams.

Same machinery and output schema as twobunch-s2e-rl/scripts/xtcav_sim_scan.py (features.npz in
Tier-0 key names, summary.json, per-step profiles), with three differences:
  - the L0AFEND input beam is a stageE_injector_beams.py beam (downsampled by FACET2-S2E's
    modifyAndSaveInputBeam, which keeps the drive/witness weight tags), chosen by the run's
    logged laser separation;
  - only the run's own streak sign is retracked (E331 runs have one TCAV sign each; the TCAV-off
    run 16035 gets none), and the BC14 coherent-power proxies at ENDBC14_2 are recorded per step;
  - --pad extends the scan by N steps of 0.25 deg at both ends (alignment margin), and --probe
    tracks only to ENDBC14_2 over an absolute L2 list (where is the BC14 peak at E331 settings?).

  OMP_NUM_THREADS=4 BMAD_OMP_THREADS=4 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageE_s2e_scan.py E331_16021 --l2ref -33.3 --pad 6
  ... --probe -37:-29:0.5 [--l1-abs -19]
-> XTCAV_analysis/sim2real/results/tier1_sim_scans/E331_<run>/<tag>/ (features.npz, summary.json)
"""

import os

_T = os.environ.get("BMAD_OMP_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = _T

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import FACET2_S2E as qs  # noqa: E402
from FACET2_S2E.beam.manipulation import modifyAndSaveInputBeam  # noqa: E402
from FACET2_S2E.simulators.bmad.core import writeBeam  # noqa: E402

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xtcav_dtotr_test import CHECKPOINT, CONFIG_FILE, S2E_ROOT, phase_scan_calibration, set_xtcav  # noqa: E402
from xtcav_sim_scan import (OUT_ROOT, image_features,  # noqa: E402
                            step_overrides, to_jsonable)
from stageD3_blen_proxy import proxies  # noqa: E402
from stageF_energy_lobes import lobe_stats  # noqa: E402
from xtcav_dtotr_test import PIXEL_UM, make_pixel_image  # noqa: E402
from FACET2_S2E.simulators.bmad.lattice.linac import setLinacGradientAuto  # noqa: E402

def screen_lobes(P):
    """Energy-lobe stats on the pixelated DTOTR screen (stageF_energy_lobes.lobe_stats, the real-data code) plus
    the weight-tag truth: per-bunch mean y [mm] and mean energy [GeV], drive - witness."""
    img, _, y_edges = make_pixel_image(P, PIXEL_UM)
    out = lobe_stats(img, 0.5 * (y_edges[:-1] + y_edges[1:]))
    d = P.weight == P.weight.max()
    if len(np.unique(P.weight)) > 1 and d.any() and (~d).any():
        out["truth"] = {"dy_DW_mm": 1e3 * float(P.y[d].mean() - P.y[~d].mean()),
                        "dE_DW_MeV": 1e-6 * float(P.energy[d].mean() - P.energy[~d].mean()),
                        "E_D_GeV": 1e-9 * float(P.energy[d].mean())}
    return out


CHAIN = ("BC11CEND", "ENDBC14_2", "BEGBC20", "XTCAVF")
BC11_COLL = "CE11334"     # BC11 energy collimator (rcollimator between the 2nd and 3rd bends)


def bc11_energy_cut(P, frac, side):
    """Remove the highest- (or lowest-) energy `frac` of the total charge: an idealised energy jaw (no betatron
    blur). Returns the surviving beam and the per-bunch charge removed (weight tags)."""
    order = np.argsort(P.energy)[::-1] if side == "high" else np.argsort(P.energy)
    cum = np.cumsum(P.weight[order])
    kill = np.zeros(len(P), bool)
    kill[order[cum <= frac * cum[-1]]] = True
    d = P.weight == P.weight.max()
    info = {"frac": frac, "side": side, "Q_cut_drive_pC": 1e12 * float(P.weight[kill & d].sum()),
            "Q_cut_witness_pC": 1e12 * float(P.weight[kill & ~d].sum()),
            "E_cut_GeV": (1e-9 * float(P.energy[kill].min() if side == "high" else P.energy[kill].max()))
            if kill.any() else None}
    return P[~kill], info


def bunch_pair(P):
    """Weight-tag per-bunch centroids along the line (TCAV off): witness - drive z (Bmad z = -ct, so > 0 = witness
    ahead) [um], drive - witness energy [MeV], per-bunch rms length [um] and live counts."""
    d = P.weight == P.weight.max()
    if len(np.unique(P.weight)) < 2 or not d.any() or d.all():
        return {}
    return {"dz_WD_um": 1e6 * float(P.z[~d].mean() - P.z[d].mean()),
            "dE_DW_MeV": 1e-6 * float(P.energy[d].mean() - P.energy[~d].mean()),
            "E_GeV": 1e-9 * float(P.energy.mean()),
            "sz_D_um": 1e6 * float(P.z[d].std()), "sz_W_um": 1e6 * float(P.z[~d].std()),
            "n_D": int(d.sum()), "n_W": int((~d).sum())}


L2_PATTERNS = ["K11_4*", "K11_5*", "K11_6*", "K11_7*", "K11_8*", "K12_*", "K13_*", "K14_*"]

REPO = Path(__file__).resolve().parents[1]
BEAMS = REPO / "results" / "stageE" / "injector"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--l2ref", type=float, default=None)
    ap.add_argument("--pad", type=int, default=0)
    ap.add_argument("--nmacro", type=float, default=1e4)
    ap.add_argument("--probe", default=None, help="LO:HI:STEP absolute L2 phases, track to ENDBC14_2 only")
    ap.add_argument("--l1-abs", type=float, default=None)
    ap.add_argument("--outtag", default=None)
    ap.add_argument("--flip-sign", action="store_true",
                    help="track the OPPOSITE Bmad TCAV sign to the run label (sign check, 11-03); tag gets _flipsign")
    ap.add_argument("--spectrometer-swap", action="store_true",
                    help="Q0D <- LGPS 3141, Q2D <- 3091 (11-03 audit: value_match has the two supplies swapped, "
                         "degenerate in E300); tag gets _specswap")
    ap.add_argument("--beam-tag", default="",
                    help="injector beam variant, e.g. _df0.65 (stageE_injector_beams.py --drive-fraction); tag gets it")
    ap.add_argument("--beam", default=None, help="L0AFEND beam file (overrides the PSDL-selected one; Stage F)")
    ap.add_argument("--topology", choices=["single", "split"], default="single",
                    help="split: K11_4..8 at --k11-phase, the scan on K12-K14 only, L2 gradient re-scaled (Stage F)")
    ap.add_argument("--k11-phase", type=float, default=0.0)
    ap.add_argument("--l0b", type=float, default=None, help="L0BPhaseSet override (DAQ: -13 in both sessions)")
    ap.add_argument("--sign", choices=["+90", "-90", "off"], default=None,
                    help="TCAV sign override (E300 configs have no xtcav_sign; Bmad sign = label, as in the E331 sims)")
    ap.add_argument("--no-l1-ramp", action="store_true",
                    help="hold L1 at the run anchor (the per-step PACT deltas follow the L2 scan, BC11 BLEN is held)")
    ap.add_argument("--stride", type=int, default=1, help="track every N-th scan step only")
    ap.add_argument("--no-wakes", action="store_true", help="short- and long-range wakes off (diagnostic)")
    ap.add_argument("--no-csr", action="store_true", help="CSR off (diagnostic)")
    ap.add_argument("--bc11-cut", type=float, default=0.0,
                    help="Stage F: remove this fraction of the total charge at the BC11 energy collimator CE11334")
    ap.add_argument("--bc11-cut-side", choices=["high", "low"], default="high",
                    help="energy side of the BC11 cut (high = drive tail, the E331 elog 'collimators against a drive tail')")
    args = ap.parse_args()

    out_dir = OUT_ROOT / args.dataset
    mc = json.loads((out_dir / "machine_config.json").read_text())
    qmap = "value_match"
    if args.spectrometer_swap:
        vm = mc["quad_mappings"]["value_match"]
        mc = {**mc, "quad_mappings": {**mc["quad_mappings"],
                                      "specswap": {**vm, "Q0DkG": vm["Q2DkG"], "Q2DkG": vm["Q0DkG"]}}}
        qmap = "specswap"
    beam = Path(args.beam) if args.beam else BEAMS / f"sep{mc['laser_separation_ps']:g}ps{args.beam_tag}" / "beam_L0AFEND.h5"
    sign = {"+90": 1.0, "-90": -1.0, "off": 0.0}[args.sign or str(mc["xtcav_sign"])] * (-1.0 if args.flip_sign else 1.0)
    tag = args.outtag or (f"probe_l1{args.l1_abs if args.l1_abs is not None else mc['L1_anchor_deg']:+.2f}"
                          if args.probe else f"l2ref{args.l2ref:+.2f}_e331beam") + ("_flipsign" if args.flip_sign and not args.outtag else "") \
        + ("_specswap" if args.spectrometer_swap and not args.outtag else "") + (args.beam_tag if not args.outtag else "")
    run_dir = out_dir / tag
    scratch = run_dir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    base = qs.loadConfig(f"/{CONFIG_FILE}", str(S2E_ROOT))
    tao = qs.initializeTao(filePath=str(S2E_ROOT), inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"],
                           csrTF=not args.no_csr, numMacroParticles=args.nmacro, scratchPath=str(scratch),
                           randomizeFileNames=True, sr_wakes_on=not args.no_wakes, lr_wakes_on=not args.no_wakes)
    if args.bc11_cut > 0:
        tao.cmd(f"set beam add_saved_at = {BC11_COLL}")
    modifyAndSaveInputBeam(str(beam), numMacroParticles=int(args.nmacro), outputBeamFilePath=tao.activeFilePath)
    tao.cmd("reinit beam")
    pristine = run_dir / "input_L0AFEND.h5"
    shutil.copy(tao.activeFilePath, pristine)
    res = {"dataset": args.dataset, "beam": str(beam), "nmacro": int(args.nmacro), "sign": sign, "steps": {},
           "topology": args.topology, "k11_phase": args.k11_phase, "l0b": args.l0b, "no_l1_ramp": args.no_l1_ramp,
           "l1_abs": args.l1_abs, "wakes": not args.no_wakes, "csr": not args.no_csr, "stride": args.stride,
           "bc11_cut": args.bc11_cut, "bc11_cut_side": args.bc11_cut_side}
    l2_all = list(np.concatenate([tao.lat_list(q, "ele.name", flags="-no_slaves") for q in L2_PATTERNS]))
    k11 = [e for e in l2_all if e.startswith("K11_")]

    def stage_f(cfg):
        if args.no_l1_ramp:
            cfg["L1PhaseSet"] = float(mc["L1_anchor_deg"]) if args.l1_abs is None else args.l1_abs
        if args.l0b is not None:
            cfg["L0BPhaseSet"] = float(args.l0b)
        return cfg

    def set_lattice(cfg):
        qs.setLattice(tao, **cfg)
        if args.topology == "split":
            for e in k11:
                tao.cmd(f"set ele {e} PHI0 = {args.k11_phase / 360.0}")
            setLinacGradientAuto(tao, l2_all, cfg["L2EnergyOffset"] + 4.5e9 - 0.335e9)
    t_run = time.perf_counter()

    if args.probe:                                   # BC14 peak search, absolute L2
        lo, hi, st = (float(x) for x in args.probe.split(":"))
        res["probe"] = []
        for l2 in np.arange(lo, hi + 1e-9, st):
            shutil.copy(pristine, tao.activeFilePath)
            cfg = stage_f(step_overrides(mc, base, 1, 0.0, qmap, l1_abs=args.l1_abs))
            cfg["L2PhaseSet"] = float(l2)
            set_lattice(cfg)
            qs.trackBeam(tao, str(S2E_ROOT), trackEnd="ENDBC14_2", **cfg)
            row = {"L1PhaseSet": cfg["L1PhaseSet"], "L2PhaseSet": float(l2),
                   "ENDBC14_2": proxies(qs.getBeamAtElement(tao, "ENDBC14_2"))}
            res["probe"].append(row)
            print(f"L2 {l2:+.2f}: BC14 sz {row['ENDBC14_2']['sigma_z_rms_um']:.1f} um, "
                  f"int lambda^2 {row['ENDBC14_2']['int_lambda2_per_mm']:.4g}/mm", flush=True)
        (run_dir / "probe.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
        return

    sv = list(mc["L2_scan_vals_deg"])
    d = 0.25 * np.sign(sv[-1] - sv[0])
    scan = ([sv[0] - d * k for k in range(args.pad, 0, -1)] + sv + [sv[-1] + d * k for k in range(1, args.pad + 1)])
    step_ids = list(range(1 - args.pad, len(sv) + args.pad + 1))
    mc_ext = {**mc, "L2_scan_vals_deg": scan,
              "L1_delta_per_step_deg": {str(i + 1): mc["L1_delta_per_step_deg"][str(min(max(s, 1), len(sv)))]
                                        for i, s in enumerate(step_ids)}}
    V, cal_scaled, rows = mc["xtcav_voltage_V"], None, []
    for i, step in enumerate(step_ids):
        if i % args.stride:
            continue
        shutil.copy(pristine, tao.activeFilePath)
        cfg = stage_f(step_overrides(mc_ext, base, i + 1, args.l2ref, qmap))
        t0 = time.perf_counter()
        set_lattice(cfg)
        set_xtcav(tao, 0.0, 0.0)
        if args.bc11_cut > 0:
            qs.trackBeam(tao, str(S2E_ROOT), trackEnd=BC11_COLL, **cfg)
            Pc, cut_info = bc11_energy_cut(qs.getBeamAtElement(tao, BC11_COLL, tToZ=False), args.bc11_cut, args.bc11_cut_side)
            writeBeam(Pc, tao.activeFilePath)
            qs.trackBeam(tao, str(S2E_ROOT), trackStart=BC11_COLL, trackEnd="DTOTR", **cfg)
        else:
            qs.trackBeam(tao, str(S2E_ROOT), trackEnd="DTOTR", **cfg)
        sres = {"config": {k: cfg[k] for k in ("L1PhaseSet", "L2PhaseSet")}, "scan_val": scan[i],
                "t_full_track_s": time.perf_counter() - t0,
                "ENDBC14_2": proxies(qs.getBeamAtElement(tao, "ENDBC14_2"))}
        if args.bc11_cut > 0:
            sres["bc11_cut"] = cut_info
        P14 = qs.getBeamAtElement(tao, "ENDBC14_2")
        if len(np.unique(P14.weight)) > 1:
            dmask = P14.weight == P14.weight.max()
            sres["ENDBC14_2_drive"], sres["ENDBC14_2_witness"] = proxies(P14[dmask]), proxies(P14[~dmask])
        P_off = qs.getBeamAtElement(tao, "DTOTR")
        sres["n_live_off"] = int(len(P_off.x))
        sres["off_sigma_x_um"] = 1e6 * qs.smallestIntervalImpliedSigma(P_off.x)
        lobes_off = screen_lobes(P_off)          # Stage F 0.5b: D-W energy-lobe offset, TCAV off
        sres["lobes_off"] = lobes_off
        sres["chain"] = {e: bunch_pair(qs.getBeamAtElement(tao, e)) for e in CHAIN}
        if sign != 0.0:
            qs.makeBeamActiveBeamFile(qs.getBeamAtElement(tao, CHECKPOINT), tao=tao)
            if cal_scaled is None:
                cal = phase_scan_calibration(tao, cfg, V)
                cal_scaled = cal["cal_scaled"]
                res["phase_scan_calibration"] = cal
                print(f"cal_scaled_sim = {cal_scaled:.2f} um/um ({cal['cal_um_per_deg']:.0f} um/deg); "
                      f"logbook 14.19 um/um (1035 um/deg)", flush=True)
            set_xtcav(tao, sign * V, 0.0)
            qs.trackBeam(tao, str(S2E_ROOT), trackStart=CHECKPOINT, trackEnd="DTOTR", **cfg)
            P_st = qs.getBeamAtElement(tao, "DTOTR")
            feats = image_features(P_st, cal_scaled)
            lob = screen_lobes(P_st)
            sres["lobes_streaked"] = lob
            feats.update({f"lob_{k}": v for k, v in lob.items() if k not in ("ok", "truth")})
            feats.update({f"lobt_{k}": v for k, v in lob.get("truth", {}).items()})
            for k in ("z_um_grid", "current_kA"):
                feats.pop(k, None)
            sres["streaked"] = feats
            rows.append({"step": step, "scan_val": scan[i], "streak_sign": sign, **feats})
        res["steps"][str(step)] = sres
        print(f"step {step} (scan {scan[i]:+.2f}): {sres['t_full_track_s']:.0f} s, BC14 int lambda^2 "
              f"{sres['ENDBC14_2']['int_lambda2_per_mm']:.4g}/mm"
              + (f", eg_sep {sres['streaked'].get('eg_sep_median_um', float('nan')):.1f} um" if sign else ""),
              flush=True)
        (run_dir / "summary.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    if rows:
        keys = sorted({k for r in rows for k in r})
        np.savez_compressed(run_dir / "features.npz",
                            **{k: np.array([r.get(k, np.nan) for r in rows], dtype=float) for k in keys})
    res["total_s"] = time.perf_counter() - t_run
    (run_dir / "summary.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    print(f"done in {res['total_s'] / 60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
