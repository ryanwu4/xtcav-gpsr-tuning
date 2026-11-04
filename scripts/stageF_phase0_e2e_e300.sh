#!/usr/bin/env bash
# Stage F Phase 0.5 (E300): end-to-end scans with the Stage F corrections, camera +90 (= Bmad -V for E300, 11-03),
# for two injector beams: the TCAV0-matched one (11.15 ps, 1.55 / 2.10 ps; split drive peak -37.43) and the
# golden 9 ps beam (split drive peak -38.94). l2ref = model drive peak - scan value at the measured BC14 plateau
# (DAQ: 15668 +7.0, 15671 +6.75, 15673 +6.75). 5 Bmad threads each (next to the 12 E331 scans).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
G=results/stageF/injector_grid
GOLD=/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/E300_15673/l2ref-38.00_value_match/input_L0AFEND.h5
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=5
run() { ds=$1; plat=$2; peak=$3; beam=$4; tag=$5; n=$6
  l2ref=$(python3 -c "print(f'{$peak - $plat:.3f}')")
  nice -n 5 $PY -u scripts/stageE_s2e_scan.py $ds --l2ref=$l2ref --pad 6 --sign -90 --beam $beam --topology split --l0b -13 \
      --no-l1-ramp --nmacro $n --outtag $tag > results/stageF/logs/e2e_${ds}_$tag.log 2>&1 & }
run TEST_15668 7.0 -37.43 $G/E300_best_d11.15_sw1.55_sd2.10/beam_L0AFEND.h5 stageF_e2e_best 1e4
run E300_15673 6.75 -37.43 $G/E300_best_d11.15_sw1.55_sd2.10/beam_L0AFEND.h5 stageF_e2e_best 1e4
run TEST_15668 7.0 -38.94 $GOLD stageF_e2e_gold9 1e4
run E300_15673 6.75 -38.94 $GOLD stageF_e2e_gold9 1e4
run E300_15671 6.75 -38.94 $GOLD stageF_e2e_gold9 1e4
wait
