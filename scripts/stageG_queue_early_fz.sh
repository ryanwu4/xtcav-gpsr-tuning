#!/bin/bash
# Stage G, GPU 1: replaces the tail of stageG_queue_early.sh (stopped 11-06 04:05). The early MFFF model never saw the
# five new inputs vary (every pool row has dS = 0 and the campaigns' fixed launch quads), so its response to them is
# untrained: their five first-layer columns are identical. The first bounded E331 fit moved all five in lockstep
# (-1.06 sigma on each dS, -0.85 sigma on each launch quad). Refit with them held at the session base row. The joint
# E300+E331 fit on this model is dropped (the BC20 model's joint fit supersedes it); then release the after-block
# chain's GPU 1 gate the way the old queue would have.
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
QLOG=$XG/results/stageF/logs/stageG_queue_early.log
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
cd $XG
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
tag=E331_G_early_fz5_vb10
echo "[$(date +%H:%M)] $tag start (GPU 1)" | tee -a $QLOG
PYTHONPATH=$XG/src $PY scripts/run_stageE_fit.py --sessions E331 --variant A --model cnf_g_early $C \
  --freeze-knobs S1ER_dkG S2ER_dkG S3ER_dkG Q19851kG Q19871kG --tag $tag > results/stageE/logs/$tag.log 2>&1
echo "[$(date +%H:%M)] $tag exit $?" | tee -a $QLOG
echo "[$(date +%H:%M)] queue done (frozen-knob replacement; early joint fit dropped)" | tee -a $QLOG
