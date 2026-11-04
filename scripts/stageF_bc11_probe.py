"""Stage F Phase 0.6: BC11 compression vs L1 in S2E, per bunch, vs the elog L1 chirp scans.

Elog BC11 BLEN vs L1 (KLYS LI11 PACT): 4/28 2 nC "11 ps" (TCAV0 8.3 ps): peak -26.4, BLEN rising again
below -31.9; 4/15 1.6 nC "13 ps": peak ~-29.5 with a shoulder ~-26.5; 4/16 1.6 nC "11 ps": peak ~-27.3,
dip ~-30, rising below -32. Tracks L0AFEND -> BL11356 (the BC11 BLEN location) over a list of L1 phases and
records per-bunch and total int lambda^2 and bunch lengths.

  BMAD_OMP_THREADS=8 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageF_bc11_probe.py E331_16022 --l1=-36:-16:0.5 --beam ...
-> results/stageF/bc11_probe/<dataset><tag>.json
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

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xtcav_dtotr_test import CONFIG_FILE, S2E_ROOT  # noqa: E402
from xtcav_sim_scan import OUT_ROOT, step_overrides, to_jsonable  # noqa: E402
from stageD3_blen_proxy import proxies  # noqa: E402
from stageF_s2e_probe import per_bunch, peak  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageF" / "bc11_probe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--beam", required=True)
    ap.add_argument("--l1", default="-36:-16:0.5")
    ap.add_argument("--l0b", type=float, default=-13.0)
    ap.add_argument("--nmacro", type=float, default=1e4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    mc = json.loads((OUT_ROOT / args.dataset / "machine_config.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / f"work_{args.dataset}{args.tag}"
    work.mkdir(parents=True, exist_ok=True)
    base = qs.loadConfig(f"/{CONFIG_FILE}", str(S2E_ROOT))
    tao = qs.initializeTao(filePath=str(S2E_ROOT), inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"],
                           csrTF=True, numMacroParticles=args.nmacro, scratchPath=str(work), randomizeFileNames=True)
    modifyAndSaveInputBeam(args.beam, numMacroParticles=int(args.nmacro), outputBeamFilePath=tao.activeFilePath)
    pristine = work / "input.h5"
    shutil.copy(tao.activeFilePath, pristine)
    lo, hi, st = (float(x) for x in args.l1.split(":"))
    res = {"dataset": args.dataset, "beam": args.beam, "L0BPhaseSet": args.l0b, "rows": []}
    t0 = time.perf_counter()
    for l1 in np.arange(lo, hi + 1e-9, st):
        shutil.copy(pristine, tao.activeFilePath)
        cfg = step_overrides(mc, base, 1, 0.0, "value_match", l1_abs=float(l1))
        cfg["L0BPhaseSet"] = float(args.l0b)
        qs.setLattice(tao, **cfg)
        qs.trackBeam(tao, str(S2E_ROOT), trackEnd="BL11356", **cfg)
        row = {"L1": float(l1), "BL11356": per_bunch(qs.getBeamAtElement(tao, "BL11356"))}
        res["rows"].append(row)
        b = row["BL11356"]
        print(f"L1 {l1:+6.2f}: int lam^2 drive {b['drive']['int_lambda2_per_mm']:.4g} witness {b['witness']['int_lambda2_per_mm']:.4g} "
              f"both {b['both']['int_lambda2_per_mm']:.4g} /mm; sz drive {b['drive']['sigma_z_rms_um']:.0f} witness "
              f"{b['witness']['sigma_z_rms_um']:.0f} um [{(time.perf_counter() - t0) / 60:.1f} min]", flush=True)
        (OUT / f"{args.dataset}{args.tag}.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    xs = np.array([r["L1"] for r in res["rows"]])
    for bnm in ("drive", "witness", "both"):
        res[f"peak_{bnm}_L1"] = peak(xs, np.array([r["BL11356"][bnm]["int_lambda2_per_mm"] for r in res["rows"]]))
    (OUT / f"{args.dataset}{args.tag}.json").write_text(json.dumps(res, indent=1, default=to_jsonable))
    print(f"PEAKS L1: drive {res['peak_drive_L1']}, witness {res['peak_witness_L1']}, both {res['peak_both_L1']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
