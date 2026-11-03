#!/usr/bin/env bash
# Stage E GPU 0 queue 3 (replaces queue 2 after Ryan 11-02: 2 restarts per arm, all steps, E331 windows with
# held-out ends + middle). Waits for the E300 reference on c_b3w (queue 2's fit, 3 restarts, left running)
# and for the c_b3w2 export; then on c_b3w2: E300 reference, E300+E331 A, E300+E331 B, E331 alone.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
while pgrep -f "[r]un_stageE_fit.py --sessions E300 --variant A --restarts 3 --model cnf_wide --tag E300_cnfwide" > /dev/null; do sleep 60; done
until [ -f models/c_b3w2_ema/bundle.yaml ] && ! pgrep -f "[s]tageE_after_widebox2" > /dev/null; do sleep 300; done
$PY $F --sessions E300 --variant A --restarts 2 --model cnf_wide2 --tag E300_w2 > $L/E300_w2.log 2>&1
$PY $F --sessions E300 E331 --variant A --restarts 2 --model cnf_wide2 --tag E300+E331_A_w2 > $L/E300+E331_A_w2.log 2>&1
$PY $F --sessions E300 E331 --variant B --restarts 2 --model cnf_wide2 --tag E300+E331_B_w2 > $L/E300+E331_B_w2.log 2>&1
$PY $F --sessions E331 --variant A --restarts 2 --model cnf_wide2 --tag E331_w2 > $L/E331_w2.log 2>&1
