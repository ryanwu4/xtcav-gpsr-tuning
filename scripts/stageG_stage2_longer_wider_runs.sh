#!/bin/bash
# Two tests of what limits the all-data model's sizes and core emittances (Ryan 11-16: "lets do both on separate
# GPUs, you can use GPU1 for this too"). scripts/stageG_stage2_convergence.py showed the best model (with2abc_tw512:
# all data, x4 centroid / covariance weights, 402 epochs = 74k steps, width 128) is as wrong on its training rows as
# on held-out rows for sizes and core emittances, and its curves were still falling when the cosine schedule cut the
# learning rate. Each run differs from with2abc_tw512 in one thing:
#   with2abc_tw512_long   804 epochs (148k steps; the cosine schedule stretches over the whole run)   GPU 0
#   with2abc_tw512_wide   hidden width 256 (128), 402 epochs                                          GPU 1
# Same table, role map, seed, paired-row loss and ten snapshots per run. Snapshots are scored as they appear
# (scripts/stageG_stage2_score_live.sh). Rerunning this script resumes a stopped run from its newest checkpoint.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-training-1116 bash scripts/stageG_stage2_longer_wider_runs.sh \
#     > results/stageG/logs/stage2_longer_wider_runs.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
TABLE=energyfb_stage1_2abc_mfff_P4096_2026-11-14
S1=energyfb_stage1_mfff_P4096_2026-11-11
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
L=results/stageG/logs
start() {   # tag epochs gpu, then further trainer options
  TAG=$1; EPOCHS=$2; GPU=$3; shift 3
  CK=$TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints
  [ -f $CK/final_ema.ckpt ] && { log "$TAG already finished"; return; }
  cp -n $TB/processed/${TABLE}_roles.json $TB/processed/${S1}_roles_$TAG.json
  NEWEST=$(ls -t $CK/last.ckpt $CK/snap-epoch=*.ckpt 2>/dev/null | head -1)
  EXTRA="--lr 1e-3 --resample-p 512 --w-mean 4 --w-cov 2 --save-every-n-epochs $((EPOCHS / 10)) $* ${NEWEST:+--resume $NEWEST}" \
    nohup setsid bash scripts/stageG_stage2_train_one.sh $TABLE $TAG $EPOCHS 2 $GPU >> $L/stage1_train_$TAG.log 2>&1 < /dev/null &
  nohup setsid bash scripts/stageG_stage2_score_live.sh $GPU $TAG >> $L/stage2_score_live_$TAG.log 2>&1 < /dev/null &
  log "$TAG started: $EPOCHS epochs on GPU $GPU${NEWEST:+, resumed from $(basename $NEWEST)}"
}
start with2abc_tw512_long 804 0
start with2abc_tw512_wide 402 1 --hidden-dim 256
wait
