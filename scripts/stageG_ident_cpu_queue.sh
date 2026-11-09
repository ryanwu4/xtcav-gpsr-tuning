#!/bin/bash
# Stage G identifiability study (Ryan 11-08 ~22:50): CPU queue, <= 64 cores (60 Bmad workers; scoring only while no
# probe runs). GPU 1 is never used; the known-answer target build borrows GPU 0 for ~1 min between or beside fits.
#   1. recovery B truth: every machine input drawn at 1 sigma (stageG_truth_state.py), Impact-T + Bmad at all 237
#      fitted steps (60 workers, ~2 h), then its known-answer targets (stageG_truth_targets.py)
#   2. Bmad checks of the real-data restricted fits as the GPU queue finishes them (fitted state only; the prior state
#      is the same as data/s2e_probe_E331_gs's gs_reset): probe, score vs surrogate and measured, bunch-length moments
#   setsid nohup scripts/stageG_ident_cpu_queue.sh >> results/stageG/logs/ident_cpu_queue.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
# Bmad probes on FACET2-S2E 361671f, the version every earlier probe used (the main checkout was pulled 11-08 21:57)
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
probe_done() { [ -f data/$1/run.log ] && grep -q "^Done:" data/$1/run.log; }
probe_ok() { [ -f data/$1/run.log ] && grep -q "^Done: .* 0 failed" data/$1/run.log; }
log "CPU queue started (pid $$)"
# 1. recovery B
TBJ=results/stageG/truth/truthB_state.json
[ -f $TBJ ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY scripts/stageG_truth_state.py --out $TBJ 2>&1 | tail -1
[ -f data/s2e_probe_E331_tB/manifest.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 \
  $PY scripts/stageF_make_bmad_probe.py --name s2e_probe_E331_tB --point tB $TBJ fitted --workers 60 2>&1 | tail -1
probe_done s2e_probe_E331_tB || scripts/stageF_bmad_probe_run.sh s2e_probe_E331_tB
log "tB probe: $(tail -1 data/s2e_probe_E331_tB/run.log)"
if probe_done s2e_probe_E331_tB; then
  # built in a temporary directory and moved in only when complete: the GPU queue waits for truth.json
  [ -f results/stageG/truth/tB/truth.json ] || { CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
    $PY scripts/stageG_truth_targets.py s2e_probe_E331_tB tB --out results/stageG/truth/tB_build 2>&1 | tail -1
    grep -q '"n_targets": 0,' results/stageG/truth/tB_build/truth.json || mv results/stageG/truth/tB_build results/stageG/truth/tB; }
else
  log "tB probe did not finish: recovery B has no targets"
fi
# 2. Bmad checks of the real-data fits, in the GPU queue's order
for tag in E331_G_scratch_sub05 E331_G_scratch_noinj E331_G_scratch_noinjsext; do
  p=s2e_probe_E331_${tag#E331_G_scratch_}
  for i in $(seq 1 240); do done_fit $tag && break; [ $i -eq 1 ] && log "waiting for $tag"; sleep 300; done
  done_fit $tag || { log "$tag not done after 20 h, skipped"; continue; }
  [ -f data/$p/manifest.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 \
    $PY scripts/stageF_make_bmad_probe.py --name $p --point ${p#s2e_probe_E331_} results/stageE/fits/$tag.json fitted --workers 60 2>&1 | tail -1
  probe_done $p || scripts/stageF_bmad_probe_run.sh $p
  log "$p probe: $(tail -1 data/$p/run.log)"
  [ -f data/$p/score.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 \
    $PY scripts/stageF_score_bmad_probe.py $p --device cpu 2>&1 | grep -v "Warning\|curve_fit\|detach" | tail -2
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch --device cpu 2>&1 \
    | grep -v "Warning\|detach" | tail -2
  log "$p scored"
done
log "CPU queue done"
