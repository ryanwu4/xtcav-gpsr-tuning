#!/usr/bin/env bash
# Stage E GPU 0 queue 7 (11-03; Ryan: use the beam-centred render, one fit each first). Waits for queue 6
# (E331_w2_bf, E331 alone, 1 restart), then the joint A and B fits, 1 restart each, beam_frame, corrected-sign
# E300 windows, 8-row chunks.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
while pgrep -f "[s]tageE_gpu_queue6.sh" > /dev/null; do sleep 60; done
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
W=step_selection_bmadsign.json
for V in A B; do
  $PY $F --sessions E300 E331 --variant $V --restarts 1 --model cnf_wide2 --e300-windows $W --beam-frame --chunk 8 \
      --tag "E300+E331_${V}_w2_bmadsign_bf" > "$L/E300+E331_${V}_w2_bmadsign_bf.log" 2>&1
done
