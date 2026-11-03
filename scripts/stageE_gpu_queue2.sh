#!/usr/bin/env bash
# Stage E GPU 0 queue 2. Now: E300 alone on the current wide model (c_b3w_ema), Stage E settings (per-run
# L2 gain, image-cut targets), 3 restarts = the E300 reference. After the wide-box-2 fine-tune exports
# models/c_b3w2_ema: the same E300 reference on c_b3w2 (does the new surrogate move E300?), then the
# joint fits A and B over E300 + E331, then E331 alone; 3 restarts each.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
$PY $F --sessions E300 --variant A --restarts 3 --model cnf_wide --tag E300_cnfwide > $L/E300_cnfwide.log 2>&1
until [ -f models/c_b3w2_ema/bundle.yaml ] && ! pgrep -f "[s]tageE_after_widebox2" > /dev/null; do sleep 300; done
$PY $F --sessions E300 --variant A --restarts 3 --model cnf_wide2 --tag E300_w2 > $L/E300_w2.log 2>&1
$PY $F --sessions E300 E331 --variant A --restarts 3 --model cnf_wide2 --tag E300+E331_A_w2 > $L/E300+E331_A_w2.log 2>&1
$PY $F --sessions E300 E331 --variant B --restarts 3 --model cnf_wide2 --tag E300+E331_B_w2 > $L/E300+E331_B_w2.log 2>&1
$PY $F --sessions E331 --variant A --restarts 3 --model cnf_wide2 --tag E331_w2 > $L/E331_w2.log 2>&1
