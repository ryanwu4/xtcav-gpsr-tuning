#!/usr/bin/env bash
# Stage F Phase 0.6: BC11 per-bunch compression vs L1 (L0B -13), for beams close to the elog L1-scan states.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
B=results/stageE/injector; G=results/stageF/injector_grid
E300G=/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier1_sim_scans/E300_15673/l2ref-38.00_value_match/input_L0AFEND.h5
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
run() { tag=$1; ds=$2; beam=$3; nice -n 5 $PY -u scripts/stageF_bc11_probe.py $ds --beam $beam --l1=-36:-16:0.5 --tag $tag > results/stageF/logs/bc11_$tag.log 2>&1 & }
run _e331_sep10.3 E331_16022 $B/sep10.3ps/beam_L0AFEND.h5          # ~ 4/28 2 nC "11 ps" (TCAV0 8.3 ps)
run _e331_sep8.8 E331_16022 $B/sep8.8ps/beam_L0AFEND.h5
run _e331_long8.2 E331_16022 $G/E331_d8.2_sw1.63_sd1.75/beam_L0AFEND.h5
run _e300_golden9 TEST_15668 $E300G                                   # ~ 4/16 1.6 nC "11 ps"
run _e300_d11 TEST_15668 $G/E300_d11_sw1.32_sd1.75/beam_L0AFEND.h5   # ~ 4/15 1.6 nC "13 ps" (TCAV0 ~9 ps)
wait
