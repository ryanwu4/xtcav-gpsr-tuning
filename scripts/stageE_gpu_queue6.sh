#!/usr/bin/env bash
# Stage E GPU 0 queue 6 (11-03 14:35): one diagnostic restart of E331 alone with the beam_frame render (46f9a18),
# to see whether the model can fit E331 once the witness is visible. Not the adopted rerun (pending Ryan).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
$PY scripts/run_stageE_fit.py --sessions E331 --variant A --restarts 1 --model cnf_wide2 --beam-frame --chunk 8 \
    --tag E331_w2_bf > results/stageE/logs/E331_w2_bf.log 2>&1
