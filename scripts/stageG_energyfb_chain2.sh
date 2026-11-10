#!/bin/bash
# Stage G energy-reference test, second pass (11-10): P1 / P2 again with the split final pass (twobunch-s2e-rl stageG-energyfb
# cbcf8ab; the first pass s2e_efb_* hit a Bmad CSR artefact in BC20). Ryan 11-09: P1 and P2 jump the CPU queue.
# Waits for the CPU queue's running Bmad check (sub02) to finish, then for each probe: build it paired with its twin
# (same rows, seeds and cached Impact-T beams), run it on twobunch-s2e-rl stageG-energyfb with the cavity feedback
# (60 workers), score it against the measured images, bunch moments, paired comparison. Then restores the CPU
# queue's item list (results/stageG/queue/cpu_items.before_efb.txt).
#   scripts/stageG_energyfb_chain2.sh   (log results/stageG/logs/energyfb_chain2.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
Q=results/stageG/queue
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
busy() { pgrep -f "^$PY scripts/stageF_|^/bin/bash scripts/stageF_bmad_probe_run.sh" > /dev/null; }
until [ -f data/s2e_probe_E331_jointA/.stageG_checked ] && ! busy; do sleep 120; done
log "CPU queue's jointA check done; energy-feedback probes (second pass) start"
for spec in "s2e_probe_E331_gs gs_reset s2e_efb2_E331_prior" "s2e_probe_E331_sub05 sub05 s2e_efb2_E331_sub05"; do
  set -- $spec
  [ -d data/$3 ] || $PY scripts/stageG_energyfb_make_probe.py --src $1 --point $2 --name $3 --mode cavity --workers 60
  grep -q "^Done:" data/$3/run.log 2>/dev/null || bash scripts/stageG_energyfb_probe_run.sh $3
  log "$3 probe: $(grep '^Done:' data/$3/run.log)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_score_bmad_probe.py $3 --device cpu 2>&1 \
    | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -2
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_probe_moments.py $3 --model cnf_g_scratch --device cpu 2>&1 \
    | grep -v "Warning\|detach" | tail -2
  $PY scripts/stageG_energyfb_compare.py $3 $1 > results/stageG/identifiability/energyfb_compare_$3.txt 2>&1
  $PY scripts/stageG_energyfb_analysis.py $3 $1 > /dev/null 2>&1
  log "$3 scored"
done
cp $Q/cpu_items.before_efb2.txt $Q/cpu_items.txt
log "CPU queue item list restored; chain done"
