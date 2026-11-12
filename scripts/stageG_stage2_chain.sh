#!/bin/bash
# Broader generation, batches b and c after a (Ryan 11-12: full box until ~11-14 00:30; generation allowed once the
# scaling study was scored). Each batch = 500 new injector points, 3,200 rows + 704 paired rows, 120 workers
# (scripts/stageG_stage2_make.py, run on the clean env). A batch is only started before the cutoff, so that it ends
# inside the full-box window (~10 h per batch).
#   scripts/stageG_stage2_chain.sh   (log results/stageG/logs/stage2_chain.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
CUTOFF=$(date -d "2026-11-13 13:30" +%s)
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
until grep -q "^Done" $TB/data/energyfb_stage2a_2026-11-12/run.log 2>/dev/null; do sleep 120; done
log "batch a: $(grep '^Done' $TB/data/energyfb_stage2a_2026-11-12/run.log | cut -c1-60)"
for spec in "b 20261202" "c 20261203"; do
  set -- $spec; NAME=energyfb_stage2$1_2026-11-12
  [ $(date +%s) -lt $CUTOFF ] || { log "batch $1 not started: past the cutoff"; break; }
  [ -d $TB/data/$NAME ] || PYTHONPATH=$TB/.worktrees/stageG_energyfb/src $PY scripts/stageG_stage2_make.py --name $NAME --points 500 --seed $2 --workers 120 | head -1
  grep -q "^Done" $TB/data/$NAME/run.log 2>/dev/null || bash scripts/stageG_campaign_run_cleanenv.sh $TB/data/$NAME
  log "batch $1: $(grep '^Done' $TB/data/$NAME/run.log | cut -c1-60)"
done
log "stage-2 chain done"
