"""Stage F Phase 0.1: where do the drive and the witness fully compress in BC14 (S2E), per bunch?

The E331 klystron complement (nonBSA_List_LINAC_L2KLYS) puts the machine's equivalent single L2 phase at the
BC14 drive plateau at -26 +- 2 deg, if K11_4..8 sit on crest; the S2E anchors E331 at about -33 deg. This probe
tracks L0AFEND -> ENDBC14_2 over a list of L2 phases and records, per bunch (weight tag), the bunch length and
int lambda^2 at ENDBC14_2, plus the equivalent L2 phase arg(sum V exp(i phi)) of the cavities as set.

Options:
  --topology single : FACET2-S2E default (one phase for K11_4..K14_*), L2 value = that phase
  --topology split  : K11_4..K11_8 at --k11-phase (default 0 = crest), the scanned value on K12-K14 only,
                      L2 gradient re-scaled to the same energy target (virtual energy feedback)
  --l0b, --l1-abs, --beam : upstream settings (L0B default -13 = the DAQ value in both sessions)

  BMAD_OMP_THREADS=8 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_s2e_probe.py E331_16022 --l2 -42:-20:0.5
-> results/stageF/bc14_probe/<dataset><tag>.json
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
from FACET2_S2E.simulators.bmad.lattice.linac import setLinacGradientAuto  # noqa: E402

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xtcav_dtotr_test import CONFIG_FILE, S2E_ROOT  # noqa: E402
from xtcav_sim_scan import OUT_ROOT, step_overrides, to_jsonable  # noqa: E402
from stageD3_blen_proxy import proxies  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BEAMS = REPO / "results" / "stageE" / "injector"
OUT = REPO / "results" / "stageF" / "bc14_probe"
E300_BEAM = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/"
                 "E300_15673/l2ref-38.00_value_match/input_L0AFEND.h5")
L2_PATTERNS = ["K11_4*", "K11_5*", "K11_6*", "K11_7*", "K11_8*", "K12_*", "K13_*", "K14_*"]
K11_PATTERNS = L2_PATTERNS[:5]


def names(tao, patterns):
    return list(np.concatenate([tao.lat_list(p, "ele.name", flags="-no_slaves") for p in patterns]))


def eq_phase(tao, elems):
    v = np.array([float(tao.ele_param(e, "ele.voltage")["ele_voltage"]) for e in elems])
    phi = np.array([float(tao.ele_param(e, "ele.phi0")["ele_phi0"]) for e in elems]) * 2 * np.pi
    z = np.sum(v * np.exp(1j * phi))
    return float(np.degrees(np.angle(z))), float(np.abs(z))


def per_bunch(P):
    drive = P.weight == P.weight.max()
    out = {"both": proxies(P)}
    if len(np.unique(P.weight)) > 1:
        out["drive"] = proxies(P[drive])
        out["witness"] = proxies(P[~drive])
    return out


def peak(xs, ys):
    """argmax with a parabolic refinement over the three points around it."""
    i = int(np.nanargmax(ys))
    if 0 < i < len(xs) - 1:
        y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            return float(xs[i] + 0.5 * (y0 - y2) / den * (xs[1] - xs[0]))
    return float(xs[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--l2", default="-42:-20:0.5", help="LO:HI:STEP")
    ap.add_argument("--topology", choices=["single", "split"], default="single")
    ap.add_argument("--k11-phase", type=float, default=0.0)
    ap.add_argument("--l0b", type=float, default=-13.0)
    ap.add_argument("--l1-abs", type=float, default=None)
    ap.add_argument("--beam", default=None)
    ap.add_argument("--nmacro", type=float, default=2e4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-wakes", action="store_true", help="short- and long-range wakes off (diagnostic)")
    ap.add_argument("--no-csr", action="store_true", help="CSR off (diagnostic)")
    args = ap.parse_args()

    mc = json.loads((OUT_ROOT / args.dataset / "machine_config.json").read_text())
    if args.beam:
        beam = Path(args.beam)
    elif args.dataset.startswith("E331"):
        beam = BEAMS / f"sep{mc['laser_separation_ps']:g}ps" / "beam_L0AFEND.h5"
    else:
        beam = E300_BEAM
    qmap = "value_match"
    if args.dataset.startswith("E331"):
        vm = mc["quad_mappings"]["value_match"]
        mc = {**mc, "quad_mappings": {**mc["quad_mappings"],
                                      "specswap": {**vm, "Q0DkG": vm["Q2DkG"], "Q2DkG": vm["Q0DkG"]}}}
        qmap = "specswap"
    l1 = args.l1_abs if args.l1_abs is not None else float(mc["L1_anchor_deg"])
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / f"work_{args.dataset}{args.tag}"
    work.mkdir(parents=True, exist_ok=True)

    base = qs.loadConfig(f"/{CONFIG_FILE}", str(S2E_ROOT))
    tao = qs.initializeTao(filePath=str(S2E_ROOT), inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"],
                           csrTF=not args.no_csr, numMacroParticles=args.nmacro, scratchPath=str(work),
                           randomizeFileNames=True, sr_wakes_on=not args.no_wakes, lr_wakes_on=not args.no_wakes)
    modifyAndSaveInputBeam(str(beam), numMacroParticles=int(args.nmacro), outputBeamFilePath=tao.activeFilePath)
    pristine = work / "input.h5"
    shutil.copy(tao.activeFilePath, pristine)
    l2_all, k11 = names(tao, L2_PATTERNS), names(tao, K11_PATTERNS)

    lo, hi, st = (float(x) for x in args.l2.split(":"))
    res = {"dataset": args.dataset, "beam": str(beam), "topology": args.topology, "k11_phase": args.k11_phase,
           "L0BPhaseSet": args.l0b, "L1PhaseSet": l1, "nmacro": int(args.nmacro), "rows": [],
           "wakes": not args.no_wakes, "csr": not args.no_csr}
    t0 = time.perf_counter()
    for l2 in np.arange(lo, hi + 1e-9, st):
        shutil.copy(pristine, tao.activeFilePath)
        cfg = step_overrides(mc, base, 1, 0.0, qmap, l1_abs=l1)
        cfg["L2PhaseSet"], cfg["L0BPhaseSet"] = float(l2), float(args.l0b)
        qs.setLattice(tao, **cfg)
        if args.topology == "split":
            for e in k11:
                tao.cmd(f"set ele {e} PHI0 = {args.k11_phase / 360.0}")
            setLinacGradientAuto(tao, l2_all, cfg["L2EnergyOffset"] + 4.5e9 - 0.335e9)
        phi_eq, v_sum = eq_phase(tao, l2_all)
        qs.trackBeam(tao, str(S2E_ROOT), trackEnd="ENDBC14_2", **cfg)
        row = {"L2": float(l2), "phi_eq": phi_eq, "V_sum_GeV": v_sum / 1e9,
               "ENDBC14_2": per_bunch(qs.getBeamAtElement(tao, "ENDBC14_2"))}
        res["rows"].append(row)
        r = row["ENDBC14_2"]
        print(f"L2 {l2:+6.2f} (phi_eq {phi_eq:+6.2f}): int lam^2 drive {r['drive']['int_lambda2_per_mm']:.4g} "
              f"witness {r['witness']['int_lambda2_per_mm']:.4g} both {r['both']['int_lambda2_per_mm']:.4g} /mm "
              f"[{(time.perf_counter() - t0) / 60:.1f} min]", flush=True)
        (OUT / f"{args.dataset}{args.tag}.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    xs = np.array([r["L2"] for r in res["rows"]]); eq = np.array([r["phi_eq"] for r in res["rows"]])
    for b in ("drive", "witness", "both"):
        ys = np.array([r["ENDBC14_2"][b]["int_lambda2_per_mm"] for r in res["rows"]])
        p = peak(xs, ys)
        res[f"peak_{b}_L2"] = p
        res[f"peak_{b}_phi_eq"] = float(np.interp(p, xs, eq))
    res["peak_spacing_deg"] = res["peak_drive_L2"] - res["peak_witness_L2"]
    (OUT / f"{args.dataset}{args.tag}.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    print(f"PEAKS: drive L2 {res['peak_drive_L2']:+.2f} (phi_eq {res['peak_drive_phi_eq']:+.2f}), witness "
          f"{res['peak_witness_L2']:+.2f} (phi_eq {res['peak_witness_phi_eq']:+.2f}), spacing {res['peak_spacing_deg']:+.2f} deg",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
