#!/bin/bash
# One stage-1 surrogate of the scaling study on a chosen GPU (Ryan 11-12: both GPUs free for two days): the recipe of
# scripts/stageG_stage1_train_subsets.sh for one role map.
#   scripts/stageG_stage1_train_one.sh <tag> <epochs> <validate every n epochs> <gpu> [seed]
# EXTRA="--w-mean 4 --w-cov 2" in the environment appends trainer options (recipe tests).
# tag names processed/energyfb_stage1_mfff_P4096_2026-11-11_roles_<tag>.json and the run trained/energyfb_stage1_mfff_<tag>_2026-11-11
set -u
TAG=$1; EPOCHS=$2; VAL=$3; GPU=$4; SEED=${5:-0}; D=2026-11-11
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=processed/energyfb_stage1_mfff_P4096_$D
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_retrack
cd $TB
echo "[$(date '+%m-%d %H:%M')] $TAG: $EPOCHS epochs, validation every $VAL, seed $SEED (GPU $GPU)"
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $T.h5 \
  --truth-h5 ${T}_truth.h5 --role-map ${T}_roles_$TAG.json --epochs $EPOCHS --val-every-n-epochs $VAL --lr 1e-4 --w-pair 0 \
  --select-metric val_old_spacing_mae_um --seed $SEED ${EXTRA:-} --out trained/energyfb_stage1_mfff_${TAG}_$D \
  > logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log 2>&1 || { echo "[$(date '+%m-%d %H:%M')] $TAG training failed"; exit 1; }
echo "[$(date '+%m-%d %H:%M')] $TAG done: $(grep '^Best checkpoint' logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log)"
