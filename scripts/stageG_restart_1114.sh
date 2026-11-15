#!/bin/bash
# Restart of the five trainings stopped by the 11-14 03:21 memory stop (the generation's workers had filled the
# box's memory; every process of the user was killed). Each resumes from its newest checkpoint with its original
# options (train --resume: weights, optimizer, schedule, epoch; the weight average restarts) and gets its scoring
# chain back. Run inside its own systemd scope, apart from the generation's:
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-training-1114 bash scripts/stageG_restart_1114.sh \
#     > results/stageG/logs/restart_1114.log 2>&1 < /dev/null &
#   tag            epoch reached   resumed from          GPU
#   r3_tw512       718 of 1,000    snap-epoch=0699       0
#   r3_wide256     552 of 1,000    last.ckpt (551)       0
#   with2a_p512    182 of 860      snap-epoch=0171       0
#   r3_half_p512   1,990 of 2,056  snap-epoch=1853       1
#   r3_seed1       813 of 1,000    last.ckpt (803)       1
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
cd $XG
L=results/stageG/logs
C() { echo "trained/energyfb_stage1_mfff_$1_2026-11-11/checkpoints/$2"; }
start() {   # tag gpu, then the training command
  TAG=$1; GPU=$2; shift 2
  nohup setsid "$@" > $L/stage1_train_$TAG.log 2>&1 < /dev/null &
  nohup setsid bash scripts/stageG_stage1_score_snaps.sh $GPU $TAG > $L/stage1_score_snaps_$TAG.log 2>&1 < /dev/null &
  echo "[$(date '+%m-%d %H:%M')] $TAG resumed on GPU $GPU"
}
R="--lr 1e-3 --resample-p 512"
EXTRA="$R --w-mean 4 --w-cov 2 --save-every-n-epochs 100 --resume $(C r3_tw512 snap-epoch=0699.ckpt)" \
  start r3_tw512 0 bash scripts/stageG_stage1_train_one.sh r3_tw512 1000 2 0
EXTRA="$R --hidden-dim 256 --save-every-n-epochs 100 --resume $(C r3_wide256 last.ckpt)" \
  start r3_wide256 0 bash scripts/stageG_stage1_train_one.sh r3_wide256 1000 2 0
EXTRA="$R --save-every-n-epochs 86 --resume $(C with2a_p512 snap-epoch=0171.ckpt)" \
  start with2a_p512 0 bash scripts/stageG_stage2_train_one.sh energyfb_stage1_2a_mfff_P4096_2026-11-13 with2a_p512 860 2 0
EXTRA="$R --save-every-n-epochs 206 --resume $(C r3_half_p512 snap-epoch=1853.ckpt)" \
  start r3_half_p512 1 bash scripts/stageG_stage1_train_one.sh r3_half_p512 2056 4 1
EXTRA="$R --save-every-n-epochs 100 --resume $(C r3_seed1 last.ckpt)" \
  start r3_seed1 1 bash scripts/stageG_stage1_train_one.sh r3_seed1 1000 2 1 1
wait
