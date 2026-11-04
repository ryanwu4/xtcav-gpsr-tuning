#!/usr/bin/env bash
# Stage F Phase 0.5b (energy lobes + per-stage chain, every 2nd step): end-to-end S2E window scans of the 12 E331 streaked runs with the Stage F corrections:
# best-match injector beam (TCAV0: delay 8.16 ps, sigma_t W 1.86 / D 2.24 ps, drive_fraction 0.72), L0B -13 (DAQ),
# split L2 topology (K11_4..8 on crest), no per-step L1 ramp, swapped spectrometer supplies. L2 is re-anchored per run
# so the model's drive BC14 peak (MODEL_PEAK, split units, from stageF_s2e_probe.py with the same beam) falls on the
# run's measured BC14 plateau step. PSDL 127.2 / 125.2 runs use the same beam with the delay shifted by -/+0.75 ps
# (review 2: ~0.7-0.85 ps per PSDL unit) when those beams exist, else the 126.2 beam (noted in the summary).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
MODEL_PEAK=${MODEL_PEAK:?set MODEL_PEAK}
G=results/stageF/injector_grid
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
for r in 16021 16022 16023 16024 16025 16027 16028 16029 16030 16032 16033 16034; do
  ds=E331_$r
  read l2ref beam <<< $(python3 - <<PYEOF
import json
mc = json.load(open("/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/$ds/machine_config.json"))
sv = mc["L2_scan_vals_deg"][mc["bc14_blen_peak_step"] - 1]
psdl = mc["psdl_delay_ps"]
b = {126.2: "E331_best_d8.16_sw1.86_sd2.24", 127.2: "E331_best_d7.41_sw1.86_sd2.24", 125.2: "E331_best_d8.91_sw1.86_sd2.24"}[psdl]
import os
if not os.path.exists(f"$G/{b}/beam_L0AFEND.h5"): b = "E331_best_d8.16_sw1.86_sd2.24"
print(f"{$MODEL_PEAK - sv:.3f} $G/{b}/beam_L0AFEND.h5")
PYEOF
)
  nice -n 5 $PY -u scripts/stageE_s2e_scan.py $ds --l2ref=$l2ref --pad 6 --spectrometer-swap --beam $beam --topology split \
      --l0b -13 --no-l1-ramp --stride 2 --outtag stageF_e2e_lobes > results/stageF/logs/e2e_lobes_$ds.log 2>&1 &
done
wait
