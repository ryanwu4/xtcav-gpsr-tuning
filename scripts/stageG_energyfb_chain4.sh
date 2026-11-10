#!/bin/bash
# Stage G energy-reference test, fourth pass (11-10): P1 (E331 prior state) with the cavity feedback on the design
# reference (stageG-energyfb 657d359) and the lattice without the L1XF X-band wake (FACET2-S2E local branch
# no-l1xf-wake 8837d9f, Ryan 11-10), paired with the old-frame
# probe s2e_probe_E331_gs; third pass s2e_efb3_E331_prior = the same with the wake.
# Waits for the third pass (chain3; the CPU queue list stays paused: cpu_items.before_efb4.txt holds it), runs the
# probe on 60 workers, scores it (measured images, bunch moments, paired comparison), restores the queue's list.
#   scripts/stageG_energyfb_chain4.sh   (log results/stageG/logs/energyfb_chain4.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff PYTHONPATH=$XG/src
F2=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake
export FACET2_S2E_ROOT=$F2 FACET2_S2E_SRC=$F2/src
Q=results/stageG/queue
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
busy() { pgrep -f "^$PY scripts/stageF_|^/bin/bash scripts/stageF_bmad_probe_run.sh" > /dev/null; }
until grep -q "chain done" results/stageG/logs/energyfb_chain3.log && ! busy; do sleep 120; done
log "third pass done; P1 on the design reference without the L1XF wake starts"
SRC=s2e_probe_E331_gs; POINT=gs_reset; NAME=s2e_efb4_E331_prior
[ -d data/$NAME ] || $PY scripts/stageG_energyfb_make_probe.py --src $SRC --point $POINT --name $NAME --mode cavity --workers 60
grep -q "^Done:" data/$NAME/run.log 2>/dev/null || bash scripts/stageG_energyfb_probe_run.sh $NAME
log "$NAME probe: $(grep '^Done:' data/$NAME/run.log)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_score_bmad_probe.py $NAME --device cpu 2>&1 \
  | grep -v "Warning\|curve_fit\|detach\|pcov" | tail -2
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY scripts/stageF_probe_moments.py $NAME --model cnf_g_scratch --device cpu 2>&1 \
  | grep -v "Warning\|detach" | tail -2
$PY scripts/stageG_energyfb_compare.py $NAME $SRC > results/stageG/identifiability/energyfb_compare_$NAME.txt 2>&1
$PY scripts/stageG_energyfb_analysis.py $NAME $SRC > /dev/null 2>&1
log "$NAME scored"
cp $Q/cpu_items.before_efb4.txt $Q/cpu_items.txt
log "CPU queue item list restored; chain done"
