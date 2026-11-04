#!/usr/bin/env bash
# Stage E GPU 0 queue 8 (Ryan 11-03, after the audit): beam_frame render + E331 treatment v2 (swapped Q0D / Q2D
# supplies, row correction only with step-matched references, BC14 feedback window cut, gain pivot at the BC14
# centre, nu_y sigma 0.10). Smoke (3 iterations, in-box steps) of the joint A fit first, then one restart each:
# E331 alone, joint A, joint B (corrected-sign E300 windows, 8-row chunks).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
W=step_selection_bmadsign.json
C="--model cnf_wide2 --e300-windows $W --beam-frame --chunk 8 --restarts 1"
$PY $F --sessions E300 E331 --variant A $C --smoke --iters 3 --tag smoke_v2 > $L/smoke_v2.log 2>&1 || exit 1
$PY $F --sessions E331 --variant A $C --tag E331_v2 > $L/E331_v2.log 2>&1
for V in A B; do
  $PY $F --sessions E300 E331 --variant $V $C --tag "E300+E331_${V}_v2" > "$L/E300+E331_${V}_v2.log" 2>&1
done
