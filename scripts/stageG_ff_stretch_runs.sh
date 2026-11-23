#!/bin/bash
# Final-focus stretch check on the E300 probes (scripts/stageG_ff_stretch_check.py; no tracking, GPU 0, 3 processes):
# the five E300 states as tracked, then the full fit (A) and the reduced fit (B) with the stretch settings and with the
# Bmad beams exchanged, and the three joint halves with the full fit's stretch settings.
#   nohup setsid bash scripts/stageG_ff_stretch_runs.sh > results/stageG/logs/ff_stretch_runs.log 2>&1 < /dev/null &
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=results/stageE/fits
A=s2e_efb_probe_E300_e331conv; FA=$F/E300_H_long_e331conv.json
B=s2e_efb_probe_E300_e331conv_sub05f_from_fit; FB=$F/E300_H_long_e331conv_sub05f_from_fit.json
run() { echo "## $*"; $PY scripts/stageG_ff_stretch_check.py "$@" 2>&1 | grep "rows  Bmad-meas\|Error\|error" ; }
for P in $A $B s2e_efb_probe_E300_joint_separate s2e_efb_probe_E300_joint_bound s2e_efb_probe_E300_joint_bound_sext; do run $P; done
run $A --ff-from $FB --tag ff_reduced
for K in Q3FFkG Q4FFkG Q5FFkG; do run $A --ff-from $FB --ff-keys $K --tag ff_reduced_$K; done
run $A --ff-from $FB --ff-keys XC1FFkG YC1FFkG YC2FFkG XC3FFkG --tag ff_reduced_correctors
run $B --ff-from $FA --tag ff_full
run $A --beams $B --tag beams_reduced
run $B --beams $A --tag beams_full
for P in s2e_efb_probe_E300_joint_separate s2e_efb_probe_E300_joint_bound s2e_efb_probe_E300_joint_bound_sext; do run $P --ff-from $FA --tag ff_full; done
echo "ended $(date '+%m-%d %H:%M')"
