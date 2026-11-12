#!/bin/bash
# Scaling at long training (11-12): the full model continued to 74,000 steps learns the transverse offsets and
# halves the bunch-length error, so the 18,500-step scaling curves understate the rows. This gives the half-size
# model the same treatment (warm start from its averaged weights, 55,500 more steps = 3,083 epochs of 18 steps), on
# GPU 0 once the long full model has finished, then scores it. Half against full at 74,000 steps = the row
# dependence with training length taken out.
#   scripts/stageG_stage1_half_long.sh   (log results/stageG/logs/stage1_train_half_long.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
cd $XG
until [ -f $TB/trained/energyfb_stage1_mfff_full_long_2026-11-11/checkpoints/final_ema.ckpt ]; do sleep 120; done
EXTRA="--init-ckpt trained/energyfb_stage1_mfff_half_2026-11-11/checkpoints/final_ema.ckpt" bash scripts/stageG_stage1_train_one.sh half_long 3083 4 0
bash scripts/stageG_stage1_score_extra.sh 0 half_long
