#!/usr/bin/env bash
# Stage F 3(b) (Ryan 11-04): E331 per-session L2 offset N(+6, 2) deg (BLEN-plateau anchor off, free-anchor test),
# per-run L2 shifts N(0, 1); E331 L1 session N(-1.5, 2) (BC14 W-D spacing); E331 TCAV voltage (streak cal) fitted
# with a 10 % prior; image only (W_SEP 0). Otherwise the queue-8 v2 settings (c_b3w2, beam_frame, 8-row chunks,
# corrected-sign E300 windows), 1 restart each.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
C="--model cnf_wide2 --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
$PY $F --sessions E300 E331 --variant B $C --tag "E300+E331_B_F3b" > "$L/E300+E331_B_F3b.log" 2>&1
$PY $F --sessions E331 --variant A $C --seed0 1 --tag E331_F3b_s1 > $L/E331_F3b_s1.log 2>&1
