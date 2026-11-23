#!/bin/bash
# Bmad's beams of every E300 and E331 state re-weighted to the charge share of the fit's own beam of the same row
# (scripts/stageG_ff_stretch_check.py --share model; no tracking, GPU 0, 3 processes): the Bmad check with the two
# bunches' charges as the fit's model has them, so that states are compared without the charge-model defect.
#   nohup setsid bash scripts/stageG_share_model_runs.sh > results/stageG/logs/share_model_runs.log 2>&1 < /dev/null &
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
run() { echo "## $*"; $PY scripts/stageG_ff_stretch_check.py "$@" 2>&1 | grep "rows  Bmad-meas\|Error\|error" ; }
for P in s2e_efb_probe_E300_e331conv s2e_efb_probe_E300_e331conv_sub05f_from_fit s2e_efb_probe_E300_joint_separate s2e_efb_probe_E300_joint_bound \
         s2e_efb_probe_E300_joint_bound_sext s2e_efb_probe_E331_limits_psdl1_gain088 s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit \
         s2e_efb_probe_E331_joint_separate_every3 s2e_efb_probe_E331_joint_bound s2e_efb_probe_E331_joint_bound_sext; do
  run $P --share model --tag share_model
done
echo "ended $(date '+%m-%d %H:%M')"
