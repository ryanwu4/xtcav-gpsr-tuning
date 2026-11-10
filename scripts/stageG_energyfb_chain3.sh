#!/bin/bash
# Stage G energy-reference test, third pass (11-10): P1 (E331 prior state) with the cavity feedback on the design
# reference (twobunch-s2e-rl stageG-energyfb 657d359: P0C 125 / 335 / 4500 / 10000 MeV), paired with the old-frame
# probe s2e_probe_E331_gs and comparable with the second pass s2e_efb2_E331_prior (reference 3.53 MeV low).
# Waits for the CPU queue's running Bmad check to finish (its list is paused: cpu_items.before_efb3.txt), runs the
# probe on 60 workers, scores it (measured images, bunch moments, paired comparison), restores the queue's list.
#   scripts/stageG_energyfb_chain3.sh   (log results/stageG/logs/energyfb_chain3.log)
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
until [ -f data/s2e_probe_E331_probe_full/.stageG_checked ] && ! busy; do sleep 120; done
log "CPU queue's probe_full check done; P1 on the design reference starts"
SRC=s2e_probe_E331_gs; POINT=gs_reset; NAME=s2e_efb3_E331_prior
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
cp $Q/cpu_items.before_efb3.txt $Q/cpu_items.txt
log "CPU queue item list restored; chain done"
