#!/bin/bash
# Step scaling in physical numbers (Ryan 11-12): once a run with periodic checkpoints (train --save-every-n-epochs)
# has finished, score every snapshot on the held-out injector points and the E331 steps (beam numbers only), then
# the final model as usual (beam numbers and image error).   scripts/stageG_stage1_score_snaps.sh <gpu> <tag> [<tag> ...]
set -u
GPU=$1; shift
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
for TAG in "$@"; do
  RUN=$TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11
  until [ -f $RUN/checkpoints/final_ema.ckpt ]; do
    grep -q "$TAG training failed" results/stageG/logs/stage1_train_$TAG.log 2>/dev/null && break
    sleep 120
  done
  for C in $RUN/checkpoints/snap-epoch=*.ckpt; do
    [ -f "$C" ] || continue
    E=$(basename $C .ckpt); E=${E#snap-epoch=}
    $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG --ckpt $C --out-tag ${TAG}_snap$E 2>&1 | grep -v "Warning" | tail -2 | cut -c1-110
  done
  echo "[$(date '+%m-%d %H:%M')] $TAG snapshots scored"
done
bash scripts/stageG_stage1_score_extra.sh $GPU "$@"
