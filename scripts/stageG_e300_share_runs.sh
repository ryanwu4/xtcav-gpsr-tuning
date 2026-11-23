#!/bin/bash
# Does Bmad's drive charge share carry the difference between the E300 states? In Bmad the share follows the laser pulse
# heights and lengths (0.775 at the full fit, 0.803 at the reduced fit, whose witness pulse is shorter); the fit's model
# keeps the share at the drive-fraction input (register item 1). Bmad's beams of each state re-weighted to another share
# (scripts/stageG_ff_stretch_check.py --share; no tracking, GPU 0, 3 processes): the full fit's beams at the reduced
# fit's share and back, the joint halves at the full fit's share, then the full fit's beams over a range of shares.
#   nohup setsid bash scripts/stageG_e300_share_runs.sh > results/stageG/logs/e300_share_runs.log 2>&1 < /dev/null &
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
A=s2e_efb_probe_E300_e331conv
B=s2e_efb_probe_E300_e331conv_sub05f_from_fit
run() { echo "## $*"; $PY scripts/stageG_ff_stretch_check.py "$@" 2>&1 | grep "rows  Bmad-meas\|Error\|error" ; }
run $A --share 0.8027 --tag share0803
run $B --share 0.7749 --tag share0775
for P in s2e_efb_probe_E300_joint_separate s2e_efb_probe_E300_joint_bound s2e_efb_probe_E300_joint_bound_sext; do run $P --share 0.7749 --tag share0775; done
for S in 0.70 0.72 0.74 0.76 0.79; do run $A --share $S --tag share$S; done
for S in 0.72 0.74 0.76; do run $B --share $S --tag share$S; done
echo "ended $(date '+%m-%d %H:%M')"
