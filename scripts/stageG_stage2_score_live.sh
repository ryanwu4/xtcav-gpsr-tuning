#!/bin/bash
# Score a run's snapshots as they appear (beam numbers at XTCAVF on the held-out injector points and the E331 steps),
# so that a run can be read while it trains (the drive x size is learned late on the combined data: an early
# snapshot says little). When the run has finished: any snapshot left, then the final model and the best-validation
# checkpoint with the image error (scripts/stageG_stage1_score_extra.sh).
#   scripts/stageG_stage2_score_live.sh <gpu> <tag>
set -u
GPU=$1; TAG=$2
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
CK=$TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints
OUT=results/stageG/stage1/surrogate
snaps() {
  for C in $CK/snap-epoch=*.ckpt; do
    [ -f "$C" ] || continue
    E=$(basename $C .ckpt); E=${E#snap-epoch=}
    [ -f $OUT/${TAG}_snap$E.json ] && continue
    [ $(($(date +%s) - $(stat -c %Y $C))) -gt 60 ] || continue   # still being written
    $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG --ckpt $C --out-tag ${TAG}_snap$E 2>&1 | grep -v "Warning" | tail -2 | cut -c1-110
    echo "[$(date '+%m-%d %H:%M')] $TAG snapshot $E scored"
  done
}
until [ -f $CK/final_ema.ckpt ]; do
  grep -q "$TAG training failed" results/stageG/logs/stage1_train_$TAG.log 2>/dev/null && { echo "[$(date '+%m-%d %H:%M')] $TAG training failed; scoring stopped"; exit 1; }
  snaps
  sleep 300
done
sleep 90
snaps
bash scripts/stageG_stage1_score_extra.sh $GPU $TAG
