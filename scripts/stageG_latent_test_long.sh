#!/bin/bash
# Beam-latent test, follow-up (Ryan 11-24: "go ahead and start it on GPU 1. If this performs well, this should be our
# new incumbent model"): the incumbent's recipe from scratch without the latent at the incumbent's full length,
# 804 epochs (148k steps). The only setting that differs from with2abc_tw512_long is --beam-latent-dim 0.
# Baselines in the table: the incumbent and its KL-weight-100 fine-tune (docs/stageG_latent_test.md).
# Scoring as in scripts/stageG_latent_test_chain.sh: held-out rows and the 237 E331 steps, never the conformal
# calibration set. Nothing that exists is changed. Rerunning the script resumes a stopped run.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-latent-long-1124 bash scripts/stageG_latent_test_long.sh \
#     > results/stageG/logs/latent_test_long.log 2>&1 < /dev/null &
set -u
GPU=1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
TABLE=energyfb_stage1_2abc_mfff_P4096_2026-11-14
S1=energyfb_stage1_mfff_P4096_2026-11-11
TAG=with2abc_tw512_long_nolatent
RECIPE="--resample-p 512 --w-mean 4 --w-cov 2 --lr 1e-3 --beam-latent-dim 0 --save-every-n-epochs 80"
OUT=results/stageG/latent_test
CK=$TB/trained/energyfb_stage1_mfff_${TAG}_2026-11-11/checkpoints
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
mkdir -p $OUT results/stageG/logs

if [ -f $CK/final_ema.ckpt ]; then
  log "$TAG already finished"
else
  cp -n $TB/processed/${TABLE}_roles.json $TB/processed/${S1}_roles_$TAG.json
  NEWEST=$(ls -t $CK/last.ckpt $CK/snap-epoch=*.ckpt 2>/dev/null | head -1)
  log "$TAG started: 804 epochs on GPU $GPU${NEWEST:+, resumed from $(basename $NEWEST)}"
  EXTRA="$RECIPE ${NEWEST:+--resume $NEWEST}" bash scripts/stageG_stage2_train_one.sh $TABLE $TAG 804 2 $GPU
fi
[ -f $CK/final_ema.ckpt ] || { log "$TAG: no model, not scored"; exit 1; }

export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff PYTHONPATH=$XG/src CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
F2=$TB/.worktrees/FACET2-S2E_361671f_noL1XFwake
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
[ -f $OUT/$TAG.json ] || $PY scripts/stageG_latent_test_score.py --tag $TAG 2>&1 | grep -v "Warning" | tail -2 | cut -c1-260
[ -f results/stageG/stage1/surrogate/$TAG.json ] || $PY scripts/stageG_stage1_surrogate_score.py --tag $TAG 2>&1 | grep -v "Warning" | head -1 | cut -c1-300
[ -f results/stageG/stage1/surrogate/${TAG}_images.json ] || $PY scripts/stageG_latent_test_images.py --tag $TAG 2>&1 | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -1 | cut -c1-300
$PY scripts/stageG_latent_test_summary.py > $OUT/summary.txt 2>&1
log "$TAG scored"
log "long run done"
