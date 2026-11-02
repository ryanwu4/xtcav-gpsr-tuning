#!/usr/bin/env bash
# Stage E GPU 0 queue 1: (1) subsets with a full-batch tail on J_win (acceptance), (2) the multi-session
# fit code on E300 alone with the D3 targets: must reproduce J_win_n16k restart by restart.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
while pgrep -f "[r]un_stageD3_fit.py --arms J_win --restarts 3 --n-particles 16384 --chunk 12 --subset-frac 0.28 --out-tag _n16k_sub28" > /dev/null; do sleep 30; done
$PY scripts/run_stageD3_fit.py --arms J_win --restarts 3 --n-particles 16384 --chunk 12 --subset-frac 0.28 \
  --subset-tail 0.25 --out-tag _n16k_sub28t25 > results/stageE/logs/J_win_n16k_sub28t25.log 2>&1
$PY scripts/run_stageE_fit.py --sessions E300 --variant A --restarts 2 --targets-tag "" \
  --tag E300_repro_n16k > results/stageE/logs/E300_repro_n16k.log 2>&1
