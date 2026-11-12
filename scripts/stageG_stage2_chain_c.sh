#!/bin/bash
# Broader generation, batch c without the cutoff (Ryan 11-12 ~14:30: keep 120 workers until this push, batches a-c,
# is done). scripts/stageG_stage2_chain.sh only starts a batch before 11-13 13:30 and the batches take longer than the
# 10 h it assumed (64 physical cores: 120 workers share them), so it will skip c; this waits for that chain to end
# and runs c if it has not run.
#   scripts/stageG_stage2_chain_c.sh   (log results/stageG/logs/stage2_chain_c.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
NAME=energyfb_stage2c_2026-11-12
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
while pgrep -f "scripts/stageG_stage2_chain.sh" > /dev/null; do sleep 120; done
grep -q "^Done" $TB/data/energyfb_stage2b_2026-11-12/run.log 2>/dev/null || { log "batch b did not finish; c not started"; exit 1; }
[ -d $TB/data/$NAME ] || PYTHONPATH=$TB/.worktrees/stageG_energyfb/src $PY scripts/stageG_stage2_make.py --name $NAME --points 500 --seed 20261203 --workers 120 | head -1
grep -q "^Done" $TB/data/$NAME/run.log 2>/dev/null || bash scripts/stageG_campaign_run_cleanenv.sh $TB/data/$NAME
log "batch c: $(grep '^Done' $TB/data/$NAME/run.log | cut -c1-60)"
