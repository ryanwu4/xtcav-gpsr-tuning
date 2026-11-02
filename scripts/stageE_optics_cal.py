"""Stage E: which E331 spectrometer setting reproduces the logbook streak calibration (14.19 um/um,
1035 um/deg)? Tracks one E331_16021 step to the BC20 checkpoint, then runs the Tier-1 5-point TCAV
phase-scan calibration for candidate FF/spectrometer quad sets.

  BMAD_OMP_THREADS=4 PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg \
    /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python scripts/stageE_optics_cal.py
"""

import os

_T = os.environ.get("BMAD_OMP_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = _T

import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import FACET2_S2E as qs  # noqa: E402
from FACET2_S2E.beam.manipulation import modifyAndSaveInputBeam  # noqa: E402

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
from xtcav_dtotr_test import CHECKPOINT, CONFIG_FILE, S2E_ROOT, phase_scan_calibration, set_xtcav  # noqa: E402
from xtcav_sim_scan import OUT_ROOT, step_overrides  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
E300 = json.loads((OUT_ROOT / "E300_15673" / "machine_config.json").read_text())["quad_mappings"]["value_match"]
VARIANTS = {
    "logbook 06:40 (Q0D=3091, Q2D=3141)": {},
    "logbook 06:40, Q0D/Q2D swapped": {"Q0DkG": -87.70, "Q2DkG": -114.21},
    "E300 04-15 spectrometer": {k: E300[k]["kG"] for k in ("Q0DkG", "Q1DkG", "Q2DkG")},
    "golden spectrometer": {"Q0DkG": -109.694, "Q1DkG": 180.862, "Q2DkG": -109.694},
}


def main():
    mc = json.loads((OUT_ROOT / "E331_16021" / "machine_config.json").read_text())
    scratch = REPO / "results" / "stageE" / "optics_cal_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    base = qs.loadConfig(f"/{CONFIG_FILE}", str(S2E_ROOT))
    tao = qs.initializeTao(filePath=str(S2E_ROOT), inputBeamFilePathSuffix=base["inputBeamFilePathSuffix"],
                           csrTF=True, numMacroParticles=1e4, scratchPath=str(scratch), randomizeFileNames=True)
    beam = REPO / "results" / "stageE" / "injector" / "sep8.8ps" / "beam_L0AFEND.h5"
    modifyAndSaveInputBeam(str(beam), numMacroParticles=10000, outputBeamFilePath=tao.activeFilePath)
    tao.cmd("reinit beam")
    cfg = step_overrides(mc, base, 1, -32.75, "value_match")
    qs.setLattice(tao, **cfg)
    set_xtcav(tao, 0.0, 0.0)
    qs.trackBeam(tao, str(S2E_ROOT), trackEnd=CHECKPOINT, **cfg)
    qs.makeBeamActiveBeamFile(qs.getBeamAtElement(tao, CHECKPOINT), tao=tao)
    ckpt = scratch / "ckpt.h5"
    shutil.copy(tao.activeFilePath, ckpt)
    out = {}
    for name, ov in VARIANTS.items():
        shutil.copy(ckpt, tao.activeFilePath)
        c = {**cfg, **ov}
        qs.setLattice(tao, **c)
        cal = phase_scan_calibration(tao, c, mc["xtcav_voltage_V"])
        out[name] = {"cal_scaled": cal["cal_scaled"], "cal_um_per_deg": cal["cal_um_per_deg"], "quads": ov}
        print(f"{name:40s}: {cal['cal_scaled']:.2f} um/um ({cal['cal_um_per_deg']:.0f} um/deg); logbook 14.19 (1035)",
              flush=True)
    (REPO / "results" / "stageE" / "optics_cal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
