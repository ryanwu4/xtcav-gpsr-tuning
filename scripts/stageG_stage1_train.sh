#!/bin/bash
# Stage 1 surrogate (Ryan 11-11: train a surrogate on the stage-1 rows): MFFF-plane flow trained from scratch on
# twobunch-s2e-rl processed/energyfb_stage1_mfff_P4096_2026-11-11 (2,876 rows, 35 inputs, sweep set
# xtcav25_l0b25_inj13f; preprocess + truth table from the worktree stageG_retrack = stageG-mfff + stageG-energyfb),
# with the from-scratch MFFF model's recipe (c_b3_ema config, lr 1e-4 cosine). Split: _roles.json (2,314 train,
# 274 validation rows by split group; the 288 rows on held-out injector points are the table's holdout = test).
# 500 epochs = 18,500 steps (the 26.5k-row from-scratch model had 70k; assumption mine).
# Stage 1 has no paired rows (every linac setting unique, no golden-injector partners), so the recipe's paired-row
# loss is off (--w-pair 0) and the best checkpoint is chosen on the validation spacing error instead of the paired delta.
#   scripts/stageG_stage1_train.sh [tag] [roles.json] [epochs]   (GPU 0)
set -u
TAG=${1:-full}; D=2026-11-11
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=processed/energyfb_stage1_mfff_P4096_$D
ROLES=${2:-${T}_roles.json}; EPOCHS=${3:-500}
RUN=trained/energyfb_stage1_mfff_${TAG}_$D
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_retrack
cd $TB
echo "[$(date +%H:%M)] stage-1 surrogate $TAG: $EPOCHS epochs, roles $ROLES (GPU 0)"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $T.h5 \
  --truth-h5 ${T}_truth.h5 --role-map $ROLES --epochs $EPOCHS --lr 1e-4 --w-pair 0 --select-metric val_old_spacing_mae_um --out $RUN \
  > logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log 2>&1 || { echo "[$(date +%H:%M)] training failed"; exit 1; }
echo "[$(date +%H:%M)] done: $(grep '^Best checkpoint' logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log)"
