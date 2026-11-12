#!/bin/bash
# Is the stage-1 surrogate's transverse error a training-length limit? (11-12: its centroid / covariance loss terms
# fall slowly and are equal on training and validation rows, as in the old 26.5k-row model at the same step count,
# which went on to 70k steps.) Continues the full model: warm start from its averaged final weights, fresh cosine
# schedule at lr 1e-4, 1,500 more epochs = 55,500 steps (74,000 in all), same rows and split (role map _roles_full_long
# = the full model's). Waits for the quarter-size training to free GPU 0.
#   scripts/stageG_stage1_train_long.sh   (log results/stageG/logs/stage1_train_full_long.log)
set -u
D=2026-11-11
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=processed/energyfb_stage1_mfff_P4096_$D
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_retrack
cd $TB
until [ -f trained/energyfb_stage1_mfff_quarter_$D/checkpoints/final_ema.ckpt ]; do sleep 120; done
echo "[$(date '+%m-%d %H:%M')] full_long: 1500 epochs from the full model's averaged weights (GPU 0)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $T.h5 \
  --truth-h5 ${T}_truth.h5 --role-map ${T}_roles_full_long.json --init-ckpt trained/energyfb_stage1_mfff_full_$D/checkpoints/final_ema.ckpt \
  --epochs 1500 --val-every-n-epochs 2 --lr 1e-4 --w-pair 0 --select-metric val_old_spacing_mae_um --out trained/energyfb_stage1_mfff_full_long_$D \
  > logs/surrogate/train_energyfb_stage1_mfff_full_long_$D.log 2>&1 || { echo "[$(date '+%m-%d %H:%M')] full_long training failed"; exit 1; }
echo "[$(date '+%m-%d %H:%M')] full_long done: $(grep '^Best checkpoint' logs/surrogate/train_energyfb_stage1_mfff_full_long_$D.log)"
