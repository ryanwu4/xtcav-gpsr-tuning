#!/bin/bash
# Stage G identifiability study: GPU 0 job queue driven by a job list (results/stageG/queue/gpu_jobs.txt), re-read
# before every job so the order can change without restarting the queue (bash reads a running script as it goes, so
# the old fixed-order queues could not be edited). Replaces stageG_ident_gpu_queue{,2}.sh (stopped 11-09 08:47; Ryan
# 11-09 ~08:40 approved the new order). GPU 1 is reserved for Ryan.
#   fit TAG ARGS...      waits until no other fit runs, then run_stageE_fit.py ARGS --tag TAG; for a recovery fit
#                        (E331_R_gb_* / E331_R_tB_*) then stageG_recovery_score.py and, with every input free, the
#                        surrogate loss on the line truth -> fitted with both MFFF surrogates (stageG_truth_loss.py)
#   run NAME COMMAND...  waits until no fit runs (except NAME side_*: beside a fit), then COMMAND once
# A line is tried once (results/stageG/queue/tried/NAME); variables come from results/stageG/queue/vars.sh.
#   setsid nohup scripts/stageG_jobqueue_gpu.sh >> results/stageG/logs/jobqueue_gpu.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
Q=results/stageG/queue
L=results/stageG/logs
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit_running() { pgrep -f "^$PY scripts/run_stageE_fit.py" > /dev/null; }
post() {   # tag args: recovery score + line evaluation
  local tag=$1 args=$2 td=
  case $tag in E331_R_gb_*) td=$TA ;; E331_R_tB_*) td=$TB ;; *) return 0 ;; esac
  done_fit $tag || return 0
  local f=results/stageE/fits/$tag
  [ -f $f.recovery.json ] || $PY scripts/stageG_recovery_score.py $f.json $td --subspace $SUB 2>&1 | tail -1
  case " $args " in *" --freeze-knobs "*) return 0 ;; esac
  [ -f $f.truthloss.json ] || $PY scripts/stageG_truth_loss.py $f.json $td --t 0 0.5 1 --device cuda 2>&1 | tail -1
  [ -f $f.truthloss_cnf_g_bc20.json ] || $PY scripts/stageG_truth_loss.py $f.json $td --t 0 1 --device cuda \
    --model cnf_g_bc20 2>&1 | tail -1
}
log "GPU job queue started (pid $$)"
idle=0
while [ $idle -lt 288 ]; do            # stop after 24 h with nothing left to do
  source $Q/vars.sh
  line=$(grep -v '^\s*#' $Q/gpu_jobs.txt | grep -v '^\s*$' | while read -r kind name rest; do
           [ -f $Q/tried/$name ] || { echo "$kind $name $rest"; break; }; done)
  if [ -z "$line" ]; then idle=$((idle + 1)); sleep 300; continue; fi
  idle=0
  read -r kind name rest <<< "$line"
  case $name in side_*) ;; *) while fit_running; do sleep 60; done ;; esac
  source $Q/vars.sh
  touch $Q/tried/$name
  if [ $kind = fit ]; then
    if done_fit $name; then
      log "$name exists, skipped"
    else
      log "$name start"
      eval "$PY scripts/run_stageE_fit.py $rest --tag $name" > $L/$name.log 2>&1
      log "$name exit $?: $(grep 'restart 0' $L/$name.log)"
    fi
    eval "post $name \"$rest\""
  elif [ $kind = run ]; then
    log "$name start"
    eval "$rest" > $L/$name.log 2>&1
    rc=$?
    [ $rc = 0 ] && touch $Q/done/$name
    log "$name exit $rc: $(grep -v 'Warning\|curve_fit\|pcov\|detach' $L/$name.log | tail -2 | tr '\n' ' ' | cut -c1-400)"
  else
    log "unknown job kind: $line"
  fi
done
log "GPU job queue stopped (24 h idle)"
