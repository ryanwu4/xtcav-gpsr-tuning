#!/bin/bash
# All-data run with the x4 centroid / covariance weights (Ryan 11-15: "lets just try a plain more weight run"; both
# GPUs until it is done). The combined trainings with the plain recipe had not learned the drive x size at ~80 % of
# their steps; on the stage-1 rows --w-mean 4 --w-cov 2 (config: 1 / 0.5) brought that forward from 11-18k to under
# 3.7k steps. Same table, role map, steps, snapshots and paired-row loss as the plain all-data run that
# scripts/stageG_stage2_train_chain.sh starts (with2abc_p512, GPU 0), so the two differ in the weights only.
#   with2abc_tw512  stage 1 + a + b + c, table energyfb_stage1_2abc_mfff_P4096_2026-11-14, GPU 1
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-weights-run-1115 bash scripts/stageG_stage2_weights_run.sh \
#     > results/stageG/logs/stage2_weights_run.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
TABLE=energyfb_stage1_2abc_mfff_P4096_2026-11-14; TAG=with2abc_tw512; GPU=1
S1=energyfb_stage1_mfff_P4096_2026-11-11
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
CH=results/stageG/logs/stage2_train_chain.log
until grep -q "with2abc_p512 started" $CH; do   # table, truth table and role map exist once the plain run has started
  grep -qE "(preprocess|truth table|role map) of $TABLE failed" $CH && { log "the chain failed on $TABLE; not started"; exit 1; }
  sleep 120
done
EPOCHS=$(grep "with2abc_p512 started" $CH | grep -o '[0-9]* epochs' | grep -o '[0-9]*')
cp $TB/processed/${TABLE}_roles.json $TB/processed/${S1}_roles_$TAG.json
EXTRA="--lr 1e-3 --resample-p 512 --w-mean 4 --w-cov 2 --save-every-n-epochs $((EPOCHS / 10))" nohup setsid bash scripts/stageG_stage2_train_one.sh $TABLE $TAG $EPOCHS 2 $GPU \
  > results/stageG/logs/stage1_train_$TAG.log 2>&1 < /dev/null &
nohup setsid bash scripts/stageG_stage1_score_snaps.sh $GPU $TAG > results/stageG/logs/stage1_score_snaps_$TAG.log 2>&1 < /dev/null &
log "$TAG started: $EPOCHS epochs on GPU $GPU (x4 weights; otherwise as with2abc_p512)"
wait
