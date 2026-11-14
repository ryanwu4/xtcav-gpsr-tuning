#!/bin/bash
# One surrogate on a merged table of stage 1 + broader-generation batches (Ryan 11-13: train as each batch lands).
# As scripts/stageG_stage1_train_one.sh, but on the named table and with the recipe's paired-row loss on (config
# w_pair 3: the batches carry golden-injector partner rows; stage-1 rows have none). Best checkpoint still by the
# validation spacing error, as for the stage-1 runs.
#   scripts/stageG_stage2_train_one.sh <table stem in processed/> <tag> <epochs> <validate every n epochs> <gpu> [seed]
#   e.g. scripts/stageG_stage2_train_one.sh energyfb_stage1_2a_mfff_P4096_2026-11-13 with2a_p512 860 2 1
# EXTRA="--lr 1e-3 --resample-p 512" in the environment appends trainer options.
# The run and its role map keep the stage-1 names so that the stage-1 scoring scripts work on it unchanged:
#   run       trained/energyfb_stage1_mfff_<tag>_2026-11-11
#   role map  processed/energyfb_stage1_mfff_P4096_2026-11-11_roles_<tag>.json (rows of the merged table: the stage-1
#             rows with their stage-1 roles, the batch rows split by group; written before the start)
set -u
TABLE=$1; TAG=$2; EPOCHS=$3; VAL=$4; GPU=$5; SEED=${6:-0}; D=2026-11-11
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=processed/$TABLE
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_retrack
cd $TB
echo "[$(date '+%m-%d %H:%M')] $TAG on $TABLE: $EPOCHS epochs, validation every $VAL, seed $SEED (GPU $GPU)"
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $T.h5 \
  --truth-h5 ${T}_truth.h5 --role-map processed/energyfb_stage1_mfff_P4096_${D}_roles_$TAG.json --epochs $EPOCHS --val-every-n-epochs $VAL --lr 1e-4 \
  --select-metric val_old_spacing_mae_um --seed $SEED ${EXTRA:-} --out trained/energyfb_stage1_mfff_${TAG}_$D \
  > logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log 2>&1 || { echo "[$(date '+%m-%d %H:%M')] $TAG training failed"; exit 1; }
echo "[$(date '+%m-%d %H:%M')] $TAG done: $(grep '^Best checkpoint' logs/surrogate/train_energyfb_stage1_mfff_${TAG}_$D.log)"
