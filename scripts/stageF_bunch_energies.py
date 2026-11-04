"""Stage F Phase 0.4: per-bunch energies at DL10 and BC11 in Bmad, single-bunch and two-bunch, vs the elog.

The elog measures drive-only and witness-only energy offsets on the DL10 and BC11 BPMs (e.g. 4/28 2 nC:
witness 0.3 MeV low DL10 / 2 MeV low BC11, drive on energy DL10 / 6 MeV high BC11; 4/23 1.6 nC:
D-W +14.2 MeV at BC11; 4/11 +11 MeV). This script tracks the run's injector beam (both bunches, and each
bunch alone, split by the +-0.1 % weight tag) from L0AFEND to BC11CEND at the run's settings, scanning L0B
(DL10 energy balance) and L1, and records each bunch's mean energy at ENDDL10 and BC11CEND and the
centroid separation after BC11 (BL11356).

  BMAD_OMP_THREADS=8 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_bunch_energies.py E331_16022 \
    --l0b -20 -17.5 -15 -12.5 -10 --l1 -23 -21 -19.8 -18 -16
-> results/stageF/bunch_energies/<dataset><tag>.json
"""

import os

_T = os.environ.get("BMAD_OMP_THREADS", "8")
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
from pmd_beamphysics import ParticleGroup  # noqa: E402

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
from xtcav_dtotr_test import CONFIG_FILE, S2E_ROOT  # noqa: E402
from xtcav_sim_scan import OUT_ROOT, step_overrides, to_jsonable  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BEAMS = REPO / "results" / "stageE" / "injector"
OUT = REPO / "results" / "stageF" / "bunch_energies"
E300_BEAM = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/"
                 "E300_15673/l2ref-38.00_value_match/input_L0AFEND.h5")
MARKERS = ("ENDDL10", "BC11CEND", "BL11356")


def split_beams(src, work):
    """Write drive-only and witness-only copies of the beam (weights kept). modifyAndSaveInputBeam
    time-centres on the mean t by default, which would put each single bunch on the RF reference;
    so the single-bunch files are shifted by the TWO-bunch mean t here and loaded without centring,
    keeping each bunch at its real arrival phase (as in the machine's shuttered-bunch measurements)."""
    P = ParticleGroup(str(src))
    drive = P.weight == P.weight.max()
    t0 = float(np.mean(P.t))                     # S2E's centring uses the unweighted mean
    out = {"both": (str(src), True)}
    for name, m in (("drive", drive), ("witness", ~drive)):
        f = work / f"{name}.h5"
        Q = P[m].copy()
        Q.t = Q.t - t0
        Q.write(str(f))
        out[name] = (str(f), False)
    return out


def bunch_stats(P):
    drive = P.weight == P.weight.max()
    two = len(np.unique(P.weight)) > 1
    res = {"n": int(len(P.x)), "E_mean_MeV": float(np.mean(P.energy) / 1e6)}
    if two:
        for name, m in (("drive", drive), ("witness", ~drive)):
            res[f"E_{name}_MeV"] = float(np.average(P.energy[m], weights=P.weight[m]) / 1e6)
            res[f"t_{name}_ps"] = float(np.average(P.t[m], weights=P.weight[m]) * 1e12)
        res["dE_DW_MeV"] = res["E_drive_MeV"] - res["E_witness_MeV"]
        res["dt_DW_ps"] = res["t_drive_ps"] - res["t_witness_ps"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--beam", default=None, help="L0AFEND beam (default: the run's stageE injector beam / E300 golden)")
    ap.add_argument("--nmacro", type=float, default=2e4)
    ap.add_argument("--l0b", type=float, nargs="+", default=[-15.0])
    ap.add_argument("--l1", type=float, nargs="+", default=None, help="absolute L1 phases (default: the run anchor)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out_dir = OUT_ROOT / args.dataset
    mc = json.loads((out_dir / "machine_config.json").read_text())
    if args.beam:
        beam = Path(args.beam)
    elif args.dataset.startswith("E331"):
        beam = BEAMS / f"sep{mc['laser_separation_ps']:g}ps" / "beam_L0AFEND.h5"
    else:
        beam = E300_BEAM
    qmap = "specswap" if args.dataset.startswith("E331") else "value_match"
    if qmap == "specswap":
        vm = mc["quad_mappings"]["value_match"]
        mc = {**mc, "quad_mappings": {**mc["quad_mappings"],
                                      "specswap": {**vm, "Q0DkG": vm["Q2DkG"], "Q2DkG": vm["Q0DkG"]}}}
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / f"work_{args.dataset}{args.tag}"
    work.mkdir(parents=True, exist_ok=True)
    beams = split_beams(beam, work)

    base = qs.loadConfig(f"/{CONFIG_FILE}", str(S2E_ROOT))
    tao = qs.initializeTao(filePath=str(S2E_ROOT), inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"],
                           csrTF=True, numMacroParticles=args.nmacro, scratchPath=str(work),
                           randomizeFileNames=True)
    pristine = {}
    for name, (f, centre) in beams.items():
        modifyAndSaveInputBeam(f, numMacroParticles=int(args.nmacro), outputBeamFilePath=tao.activeFilePath,
                               timeCenterTF=centre)
        pristine[name] = work / f"input_{name}.h5"
        shutil.copy(tao.activeFilePath, pristine[name])

    l1_list = args.l1 if args.l1 is not None else [float(mc["L1_anchor_deg"])]
    res = {"dataset": args.dataset, "beam": str(beam), "nmacro": int(args.nmacro), "rows": []}
    t0 = time.perf_counter()
    for l0b in args.l0b:
        for l1 in l1_list:
            cfg = step_overrides(mc, base, 1, 0.0, qmap, l1_abs=l1)     # L2 irrelevant upstream of L2
            cfg["L0BPhaseSet"] = float(l0b)
            row = {"L0BPhaseSet": l0b, "L1PhaseSet": l1}
            for name, f in pristine.items():
                shutil.copy(f, tao.activeFilePath)
                qs.setLattice(tao, **cfg)
                qs.trackBeam(tao, str(S2E_ROOT), trackEnd="BL11356", **cfg)
                row[name] = {m: bunch_stats(qs.getBeamAtElement(tao, m)) for m in MARKERS}
            # single-bunch D-W from separate tracks (the elog measurement), two-bunch from the joint track
            for m in MARKERS:
                row[f"single_dE_DW_MeV_{m}"] = row["drive"][m]["E_mean_MeV"] - row["witness"][m]["E_mean_MeV"]
            res["rows"].append(row)
            b = row["both"]
            print(f"L0B {l0b:+6.2f} L1 {l1:+6.2f}: single D-W DL10 {row['single_dE_DW_MeV_ENDDL10']:+6.2f} "
                  f"BC11 {row['single_dE_DW_MeV_BC11CEND']:+6.2f} MeV | two-bunch D-W DL10 {b['ENDDL10']['dE_DW_MeV']:+6.2f} "
                  f"BC11 {b['BC11CEND']['dE_DW_MeV']:+6.2f} MeV, dt after BC11 {b['BL11356']['dt_DW_ps']:+6.2f} ps "
                  f"(DL10 {b['ENDDL10']['dt_DW_ps']:+6.2f}) [{(time.perf_counter() - t0) / 60:.1f} min]", flush=True)
            (OUT / f"{args.dataset}{args.tag}.json").write_text(json.dumps(res, indent=1, default=to_jsonable))


if __name__ == "__main__":
    sys.exit(main())
