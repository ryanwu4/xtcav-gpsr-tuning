#!/bin/bash
# Training on the broader generation as each batch lands (Ryan 11-13), after the stage 1 + batch a model started by
# hand (with2a_p512): when batch b, then c, has finished tracking, build the merged table at MFFF (stage 1 + all
# batches so far; same sweep set and flags as stage 1), its truth table and role map (every row keeps its earlier
# role; the new batch split by group, scripts/stageG_stage2_roles.py), and train the same recipe on it: lr 1e-3,
# 512 particles per row, paired-row loss on, 74,000 steps (the stage 1 + a model's), 10 snapshots, scored by
# scripts/stageG_stage1_score_snaps.sh (stage 1's held-out rows, the E331 steps, each batch's held-out points).
#   with2ab_p512   stage 1 + a + b   table energyfb_stage1_2ab_mfff_P4096_2026-11-14    GPU 1
#   with2abc_p512  stage 1 + a + b + c     energyfb_stage1_2abc_mfff_P4096_2026-11-14   GPU 0
#   nohup setsid bash scripts/stageG_stage2_train_chain.sh > results/stageG/logs/stage2_train_chain.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WR=$TB/.worktrees/stageG_retrack
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
STEPS=74000
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
SUB=energyfb_stage1_2026-11-10,energyfb_stage2a_2026-11-12
BASE=energyfb_stage1_2a_mfff_P4096_2026-11-13
for spec in "b ab 1 20261114" "c abc 0 20261115"; do
  set -- $spec; B=$1; SET=$2; GPU=$3; SEED=$4
  NAME=energyfb_stage2${B}_2026-11-12; TABLE=energyfb_stage1_2${SET}_mfff_P4096_2026-11-14; TAG=with2${SET}_p512
  SUB=$SUB,$NAME
  until grep -q "^Done" $TB/data/$NAME/run.log 2>/dev/null; do sleep 300; done
  log "batch $B finished: $(grep '^Done' $TB/data/$NAME/run.log | cut -c1-60)"
  cd $TB
  PYTHONPATH=$WR/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY -m twobunch_s2e_rl.surrogate.preprocess --subdir $SUB --sweep-set xtcav25_l0b25_inj13f \
    --treaty-point MFFF --transmission per_sample --P 4096 --out processed/$TABLE.h5 > logs/surrogate/preprocess_$TABLE.log 2>&1 \
    || { log "preprocess of $TABLE failed"; exit 1; }
  log "$(tail -2 logs/surrogate/preprocess_$TABLE.log | head -1 | cut -c1-150)"
  PYTHONPATH=$WR/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY $WR/scripts/build_truth_table_2026-10-21.py --table processed/$TABLE.h5 --workers 8 \
    --treaty-point MFFF > logs/surrogate/truth_$TABLE.log 2>&1 || { log "truth table of $TABLE failed"; exit 1; }
  cd $XG
  $PY scripts/stageG_stage2_roles.py --table $TABLE --base $BASE --tag $TAG --seed $SEED > results/stageG/logs/stage2_roles_$TAG.log 2>&1 \
    || { log "role map of $TABLE failed"; exit 1; }
  log "$(tail -1 results/stageG/logs/stage2_roles_$TAG.log | cut -c1-150)"
  SPE=$(grep -o '([0-9]* steps per epoch' results/stageG/logs/stage2_roles_$TAG.log | grep -o '[0-9]*')
  EPOCHS=$((STEPS / SPE))
  EXTRA="--lr 1e-3 --resample-p 512 --save-every-n-epochs $((EPOCHS / 10))" nohup setsid bash scripts/stageG_stage2_train_one.sh $TABLE $TAG $EPOCHS 2 $GPU \
    > results/stageG/logs/stage1_train_$TAG.log 2>&1 < /dev/null &
  nohup setsid bash scripts/stageG_stage1_score_snaps.sh $GPU $TAG > results/stageG/logs/stage1_score_snaps_$TAG.log 2>&1 < /dev/null &
  log "$TAG started: $EPOCHS epochs of $SPE steps on GPU $GPU"
  BASE=$TABLE
done
log "training chain done (both trainings started)"
