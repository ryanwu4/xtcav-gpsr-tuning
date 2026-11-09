#!/bin/bash
# Stage G identifiability study: CPU Bmad-check queue driven by results/stageG/queue/cpu_items.txt (TAG PROBE_SUFFIX
# real|rec, highest priority first), re-read every poll. Replaces stageG_ident_cpu_queue{,2}.sh (stopped 11-09 08:47).
# <= 64 cores: 60 Bmad workers, one probe at a time, scoring (16 threads) only while no probe runs; before each check
# it waits for any probe or scoring job still running (e.g. one the stopped queues left behind).
# Per item, once its fit is done: Bmad probe at the fitted state (all 237 steps), scored against the fit's targets
# (measured images, or the known-answer images for a recovery fit), and for real-data fits the bunch-length moments.
#   setsid nohup scripts/stageG_jobqueue_cpu.sh >> results/stageG/logs/jobqueue_cpu.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
# Bmad probes on FACET2-S2E 361671f, the version every earlier probe used (the main checkout was pulled 11-08 21:57)
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
Q=results/stageG/queue
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
probe_done() { [ -f data/$1/run.log ] && grep -q "^Done:" data/$1/run.log; }
busy() { pgrep -f "^$PY scripts/stageF_|^/bin/bash scripts/stageF_bmad_probe_run.sh" > /dev/null; }
check() {   # tag suffix kind
  local tag=$1 p=s2e_probe_E331_$2 kind=$3
  while busy; do sleep 60; done
  [ -f data/$p/manifest.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 \
    $PY scripts/stageF_make_bmad_probe.py --name $p --point $2 results/stageE/fits/$tag.json fitted --workers 60 2>&1 | tail -1
  probe_done $p || scripts/stageF_bmad_probe_run.sh $p
  log "$p probe: $(tail -1 data/$p/run.log)"
  [ -f data/$p/score.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 \
    $PY scripts/stageF_score_bmad_probe.py $p --device cpu 2>&1 | grep -v "Warning\|curve_fit\|detach" | tail -2
  [ $kind = real ] && [ ! -f data/$p/moments_cnf_g_scratch.json ] && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 \
    $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch --device cpu 2>&1 | grep -v "Warning\|detach" | tail -2
  [ -f data/$p/score.json ] && touch data/$p/.stageG_checked
  log "$p scored"
}
log "CPU job queue started (pid $$)"
idle=0
while [ $idle -lt 576 ]; do             # stop after 48 h with nothing ready
  ran=0
  mapfile -t items < <(grep -v '^\s*#' $Q/cpu_items.txt | grep -v '^\s*$')
  for it in "${items[@]}"; do
    read -r tag sfx kind <<< "$it"
    [ -f data/s2e_probe_E331_$sfx/.stageG_checked ] && continue
    if done_fit $tag; then check $tag $sfx $kind; ran=1; break; fi
  done
  if [ $ran = 0 ]; then idle=$((idle + 1)); sleep 300; else idle=0; fi
done
log "CPU job queue stopped (48 h idle)"
