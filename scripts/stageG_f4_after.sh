#!/bin/bash
# Queue F4's c_f unbounded pair (old XTCAVF frame), moved off GPU 0 for the from-scratch MFFF model (Ryan 11-05):
# runs on GPU 1 after the Stage G block chain. Same flags as stageF_gpu_queue_F4.sh.
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$XG/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
until grep -q "stage G chain done" results/stageF/logs/stageG_after_block.log 2>/dev/null; do sleep 300; done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
$PY scripts/run_stageE_fit.py --sessions E331 --variant A --model cnf_f $C --tag E331_F3b_f > results/stageE/logs/E331_F3b_f.log 2>&1
echo "[$(date +%H:%M)] E331_F3b_f exit $?"
$PY scripts/run_stageE_fit.py --sessions E300 E331 --variant B --model cnf_f $C --tag "E300+E331_B_F3b_f" > "results/stageE/logs/E300+E331_B_F3b_f.log" 2>&1
echo "[$(date +%H:%M)] E300+E331_B_F3b_f exit $?"
