#!/bin/bash
# E331 prior state in the final set-up (11-11): the 237 scan steps of s2e_efb4_E331_prior (same rows, knobs, seeds,
# cached beams) tracked as stage 1 is: Bmad 20261023 (clean env), single pass, 320 CSR bins. Answers how far the
# old-build numbers at the measured states (Bmad vs measured 1.84, median spacing -25 um) carry over.
# Waits for stage 1 to finish (it holds the 60 cores), runs the probe, scores it against the measured images.
#   scripts/stageG_prior_state_final_chain.sh   (log results/stageG/logs/prior_state_final_chain.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
S1=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/energyfb_stage1_2026-11-10
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
SRC=s2e_efb4_E331_prior; POINT=gs_reset; NAME=s2e_efb5_E331_prior
until grep -q "^Done" $S1/run.log && ! pgrep -f "injector_campaign $S1/config.yaml" > /dev/null; do sleep 60; done
log "stage 1 done; E331 prior state in the final set-up starts"
[ -d data/$NAME ] || $PY scripts/stageG_energyfb_make_probe.py --src $SRC --point $POINT --name $NAME --mode cavity --workers 60 --single-pass --csr-bins 320
grep -q "^Done" data/$NAME/run.log 2>/dev/null || bash scripts/stageG_campaign_run_cleanenv.sh $NAME
log "$NAME probe: $(grep '^Done' data/$NAME/run.log)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_score_bmad_probe.py $NAME --device cpu 2>&1 \
  | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -2
$PY scripts/stageG_energyfb_compare.py $NAME $SRC > results/stageG/identifiability/energyfb_compare_$NAME.txt 2>&1
log "$NAME scored; chain done"
