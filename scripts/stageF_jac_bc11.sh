#!/usr/bin/env bash
# Stage F Phase 0.7b: BC11 energy collimation (E331 3-13 % loss, "against a drive tail") + combos; one-at-a-time S2E sensitivity of the E331 separation curves around the Phase 0.5 state
# (stageF_e2e settings), runs 16022 (-90) and 16029 (+90), wide scan (pad 16 = +-4 deg past the measured range,
# every 2nd step) so the comparison can re-anchor each variant on its own drive BC14 peak (post hoc).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
G=results/stageF/injector_grid
B=$G/E331_best_d8.16_sw1.86_sd2.24/beam_L0AFEND.h5
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=${BMAD_OMP_THREADS:-8}
run() { ds=$1; knob=$2; shift 2
  read l2ref l1 <<< $(python3 -c "
import json; mc=json.load(open('/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/$ds/machine_config.json'))
print(f\"{-38.36 - mc['L2_scan_vals_deg'][mc['bc14_blen_peak_step'] - 1]:.3f} {mc['L1_anchor_deg']:.4f}\")")
  args=("$@"); args=("${args[@]//L1M/$(python3 -c "print($l1 - 1.5)")}"); args=("${args[@]//L1P/$(python3 -c "print($l1 + 1.5)")}")
  nice -n 5 $PY -u scripts/stageE_s2e_scan.py $ds --l2ref=$l2ref --pad 16 --stride 2 --spectrometer-swap --topology split \
      --no-l1-ramp --outtag stageF_jac_$knob "${args[@]}" > results/stageF/logs/jac_${ds}_$knob.log 2>&1 &
}
for ds in E331_16022 E331_16029; do
  run $ds cut04    --beam $B --l0b -13 --bc11-cut 0.04
  run $ds cut08    --beam $B --l0b -13 --bc11-cut 0.08
  run $ds cut12    --beam $B --l0b -13 --bc11-cut 0.12
  run $ds cut08lo  --beam $B --l0b -13 --bc11-cut 0.08 --bc11-cut-side low
  run $ds l1m_cut12 --beam $B --l0b -13 --l1-abs L1M --bc11-cut 0.12
done
wait
