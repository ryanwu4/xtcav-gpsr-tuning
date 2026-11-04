#!/usr/bin/env bash
# Stage F 3(b), GPU 1 after the joint B fit (Ryan 11-04): the E331-alone fit pulled the TCAV voltage to -40 % (4 sigma on
# the 10 % prior; printout 1035, refs ~1150-1200 um/deg), so rerun it with the voltage HARD-bounded to +-10 % (tanh),
# the 10 % prior kept; everything else as E331_F3b. Replaces the planned second restart (E331_F3b_s1).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
while kill -0 3246518 2>/dev/null; do sleep 30; done        # the joint B fit on GPU 1
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
C="--model cnf_wide2 --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
$PY $F --sessions E331 --variant A $C --smoke --iters 3 --tag smoke_F3b_vb10 > $L/smoke_F3b_vb10.log 2>&1 || exit 1
$PY $F --sessions E331 --variant A $C --tag E331_F3b_vb10 > $L/E331_F3b_vb10.log 2>&1
