#!/bin/bash
# Stage G identifiability study, follow-ups: Bmad checks of stageG_ident_gpu_queue2.sh's fits, <= 64 cores (60 Bmad
# workers, one probe at a time; scoring only while no probe runs), the same steps as stageG_ident_cpu_queue.sh.
# Starts only once the first CPU queue (pid 544004) can no longer start a check: it has exited, or the first GPU queue
# has exited and every one of its finished fits has been checked.
#   setsid nohup scripts/stageG_ident_cpu_queue2.sh >> results/stageG/logs/ident_cpu_queue2.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
# Bmad probes on FACET2-S2E 361671f, the version every earlier probe used (the main checkout was pulled 11-08 21:57)
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
G1=507511 C1=544004
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
probe_done() { [ -f data/$1/run.log ] && grep -q "^Done:" data/$1/run.log; }
# the first CPU queue's items (tag:suffix), as in stageG_ident_cpu_queue.sh
ITEMS1="E331_G_scratch_sub05:sub05 E331_G_scratch_noinj:noinj E331_G_scratch_noinjsext:noinjsext
E331_R_gb_full:R_gb_full E331_R_gb_sub05:R_gb_sub05 E331_R_tB_full:R_tB_full E331_R_tB_sub05:R_tB_sub05
E331_R_gb_noinj:R_gb_noinj E331_R_gb_noinjsext:R_gb_noinjsext E331_R_tB_noinj:R_tB_noinj E331_R_tB_noinjsext:R_tB_noinjsext"
first_idle() {
  kill -0 $C1 2>/dev/null || return 0
  kill -0 $G1 2>/dev/null && return 1
  pgrep -f "stageF_bmad_probe_run|stageF_make_bmad_probe|stageF_score_bmad_probe|stageF_probe_moments" > /dev/null && return 1
  for it in $ITEMS1; do
    done_fit ${it%%:*} && [ ! -f data/s2e_probe_E331_${it#*:}/.stageG_checked ] && return 1
  done
  return 0
}
log "CPU queue 2 started (pid $$)"
until first_idle; do sleep 300; done
log "first CPU queue idle or gone: $(tail -1 results/stageG/logs/ident_cpu_queue.log)"
# <fit tag>:<probe suffix>:<real|rec>, highest priority first
ITEMS="E331_G_scratch_twin:twin:real E331_R_tB_twin:R_tB_twin:rec E331_R_tB_lam1e2:R_tB_lam1e2:rec
E331_R_tB_lam1e3:R_tB_lam1e3:rec E331_R_gb_twin:R_gb_twin:rec"
check() {   # tag suffix kind
  local tag=$1 p=s2e_probe_E331_$2 kind=$3
  [ -f data/$p/manifest.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 \
    $PY scripts/stageF_make_bmad_probe.py --name $p --point $2 results/stageE/fits/$tag.json fitted --workers 60 2>&1 | tail -1
  probe_done $p || scripts/stageF_bmad_probe_run.sh $p
  log "$p probe: $(tail -1 data/$p/run.log)"
  [ -f data/$p/score.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 \
    $PY scripts/stageF_score_bmad_probe.py $p --device cpu 2>&1 | grep -v "Warning\|curve_fit\|detach" | tail -2
  [ $kind = real ] && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch \
    --device cpu 2>&1 | grep -v "Warning\|detach" | tail -2
  [ -f data/$p/score.json ] && touch data/$p/.stageG_checked
  log "$p scored"
}
for i in $(seq 1 576); do            # 48 h of 5-min polls
  ran=0 left=0
  for it in $ITEMS; do
    IFS=: read tag sfx kind <<< "$it"
    [ -f data/s2e_probe_E331_$sfx/.stageG_checked ] && continue
    left=1
    if done_fit $tag; then check $tag $sfx $kind; ran=1; break; fi
  done
  [ $left = 0 ] && break
  [ $ran = 0 ] && sleep 300
done
log "CPU queue 2 done"
