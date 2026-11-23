#!/bin/bash
# Beam-latent test (Ryan 11-22, "go ahead and use GPU 1 for this, proceed through all 3 steps autonomously").
# Question: the incumbent surrogate (with2abc_tw512_long, bundle c_h_long_ema) describes a simulated beam in 6D
# well only when its per-beam latent is inferred from that beam; from the knobs alone it does not
# (docs/stageG_latent_test.md). Does training with less or no reliance on the latent fix that, and what does it
# cost in sharpness?
#   1  cheap test   fine-tunes of the incumbent, 30 epochs (5.5k steps) at lr 1e-4, same loss weights, with the KL
#                   weight on the latent at 1 (control: what 30 more epochs do on their own), 10, 100, 1000
#   2  clean test   the incumbent's recipe from scratch with no latent (--beam-latent-dim 0), 402 epochs (74k
#                   steps); its like-for-like baseline is with2abc_tw512 (same recipe and length, with the latent)
#   3  scoring      after each run: stageG_latent_test_score.py (6D radius from the knobs, slice energy spread, LPS
#                   image; held-out rows), stageG_stage1_surrogate_score.py (beam numbers at XTCAVF),
#                   stageG_latent_test_images.py (image error against Bmad, 237 E331 steps); the table is rewritten
#                   after every run: results/stageG/latent_test/summary.txt
# Ryan's choices (11-22): step 2 runs whatever step 1 shows; the KL sweep 10 / 100 / 1000 (the control at 1 is my
# addition); scoring on held-out rows and the E331 steps only, never the conformal calibration set; own scripts and
# own log file, GPU 1 only.
# Nothing that exists is changed: new run folders, role-map copies, logs and result files only. The incumbent's
# checkpoint and bundle are read, never written. Rerunning the script skips finished runs and resumes a stopped one.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-latent-test-1123 bash scripts/stageG_latent_test_chain.sh \
#     > results/stageG/logs/latent_test_chain.log 2>&1 < /dev/null &
set -u
GPU=1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
TABLE=energyfb_stage1_2abc_mfff_P4096_2026-11-14
S1=energyfb_stage1_mfff_P4096_2026-11-11
INCUMBENT=trained/energyfb_stage1_mfff_with2abc_tw512_long_2026-11-11/checkpoints/final_ema.ckpt
RECIPE="--resample-p 512 --w-mean 4 --w-cov 2"
OUT=results/stageG/latent_test
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
mkdir -p $OUT results/stageG/logs

score_env() {
  export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
  F2=$TB/.worktrees/FACET2-S2E_361671f_noL1XFwake
  export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
}
latent_score() {   # tag
  [ -f $OUT/$1.json ] || ( score_env; $PY scripts/stageG_latent_test_score.py --tag $1 2>&1 | grep -v "Warning" | tail -2 | cut -c1-260 )
}
score() {   # tag: all three scores of a finished run, then the table
  TAG=$1
  [ -f $TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints/final_ema.ckpt ] || { log "$TAG: no model, not scored"; return; }
  latent_score $TAG
  ( score_env
    [ -f results/stageG/stage1/surrogate/$TAG.json ] || $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG 2>&1 | grep -v "Warning" | head -1 | cut -c1-300
    [ -f results/stageG/stage1/surrogate/${TAG}_images.json ] || $PY scripts/stageG_latent_test_images.py --tag $TAG 2>&1 | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -1 | cut -c1-300 )
  $PY scripts/stageG_latent_test_summary.py > $OUT/summary.txt 2>&1
  log "$TAG scored"
}
train() {   # tag epochs validate-every, then trainer options
  TAG=$1; EPOCHS=$2; VAL=$3; shift 3
  CK=$TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints
  [ -f $CK/final_ema.ckpt ] && { log "$TAG already finished"; return; }
  cp -n $TB/processed/${TABLE}_roles.json $TB/processed/${S1}_roles_$TAG.json
  NEWEST=$(ls -t $CK/last.ckpt $CK/snap-epoch=*.ckpt 2>/dev/null | head -1)
  OPTS="$*"
  [ -n "$NEWEST" ] && OPTS=$(echo "$OPTS" | sed 's/--init-ckpt [^ ]*//')   # a stopped run resumes from its own checkpoint
  log "$TAG started: $EPOCHS epochs on GPU $GPU${NEWEST:+, resumed from $(basename $NEWEST)}"
  EXTRA="$RECIPE $OPTS ${NEWEST:+--resume $NEWEST}" bash scripts/stageG_stage2_train_one.sh $TABLE $TAG $EPOCHS $VAL $GPU
}

log "beam-latent test: baselines"
latent_score with2abc_tw512_long
latent_score with2abc_tw512
$PY scripts/stageG_latent_test_summary.py > $OUT/summary.txt 2>&1

log "step 1: fine-tunes of the incumbent with the KL weight raised"
for B in 1 10 100 1000; do
  TAG=with2abc_tw512_long_kl$B
  train $TAG 30 5 --lr 1e-4 --beam-latent-beta $B --init-ckpt $INCUMBENT
  score $TAG
done
log "step 1 done"

log "step 2: the recipe from scratch without the latent"
TAG=with2abc_tw512_nolatent
train $TAG 402 2 --lr 1e-3 --beam-latent-dim 0 --save-every-n-epochs 40
score $TAG
log "chain done"
