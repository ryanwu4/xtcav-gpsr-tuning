#!/bin/bash
# Score further stage-1 surrogates as they finish (as stageG_stage1_score_chain.sh, for the tags given): beam numbers
# on the held-out injector points and the E331 steps, image error on the E331 steps; final averaged weights and the
# best-validation checkpoint.   scripts/stageG_stage1_score_extra.sh <gpu> <tag> [<tag> ...]
set -u
GPU=$1; shift
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
F2=$TB/.worktrees/FACET2-S2E_361671f_noL1XFwake
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
for TAG in "$@"; do
  until [ -f $TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints/final_ema.ckpt ]; do
    grep -q "$TAG training failed" results/stageG/logs/stage1_train_$TAG.log 2>/dev/null && break
    sleep 120
  done
  [ -f $TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints/final_ema.ckpt ] || { log "$TAG: no model"; continue; }
  sleep 30
  for C in "final_ema.ckpt $TAG" "best ${TAG}_best"; do
    set -- $C
    $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG --ckpt $1 --out-tag $2 2>&1 | grep -v "Warning" | tail -2 | cut -c1-300
    $PY scripts/stageG_stage1_surrogate_images.py --tag $TAG --ckpt $1 --out-tag $2 2>&1 | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -1
  done
  log "$TAG scored"
done
log "extra scoring done"
