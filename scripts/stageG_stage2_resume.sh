#!/bin/bash
# Broader generation, restart after the 11-13 07:13 stop (every process of the login session was killed when the
# user's systemd manager stopped; batch a was at 3,893 of 3,904 rows, b and c not started). Finishes a (the campaign
# resumes the missing rows), then runs b and c as scripts/stageG_stage2_chain.sh would have; no cutoff (Ryan 11-12:
# 120 workers until this push is done).   scripts/stageG_stage2_resume.sh   (log results/stageG/logs/stage2_resume.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
for spec in "a 20261201" "b 20261202" "c 20261203"; do
  set -- $spec; NAME=energyfb_stage2$1_2026-11-12
  [ -d $TB/data/$NAME ] || PYTHONPATH=$TB/.worktrees/stageG_energyfb/src $PY scripts/stageG_stage2_make.py --name $NAME --points 500 --seed $2 --workers 120 | head -1
  grep -q "^Done" $TB/data/$NAME/run.log 2>/dev/null || bash scripts/stageG_campaign_run_cleanenv.sh $TB/data/$NAME
  log "batch $1: $(grep '^Done' $TB/data/$NAME/run.log | cut -c1-60)"
done
log "stage-2 generation done"
