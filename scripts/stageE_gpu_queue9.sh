#!/usr/bin/env bash
# Stage E queue 9 (Ryan 11-03 late): drive-witness separation term in the image fit (--w-sep 0.01), E331 alone
# started from the separation probe's state (nominal start, L2 held at the BC14 anchor). Alongside on CPU: the
# probe again with the cathode charge held at 2150 pC. Then joint B (E300 from its own fit, E331 from E331_sep)
# and joint A (nominal start). Waits for the four probe runs first (CPU budget).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
F=scripts/run_stageE_fit.py
L=results/stageE/logs
P=results/stageE/sep_probe
for t in phys_base loose_base phys_v2 loose_v2; do
  while [ ! -f $P/$t.json ]; do sleep 60; done
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=32 PYTHONPATH=$PWD/src nice -n 5 $PY scripts/stageE_sep_probe.py --arm phys \
    --init baseline --freeze distgen:total_charge:value --tag phys_base_qhold > $L/sep_probe_phys_base_qhold.log 2>&1 &
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTHONPATH=$PWD/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="--model cnf_wide2 --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --w-sep 0.01"
$PY $F --sessions E331 --variant A $C --init-state $P/phys_base.json --tag E331_sep > $L/E331_sep.log 2>&1 || exit 1
$PY $F --sessions E300 E331 --variant B $C --init-state results/stageE/fits/E300_w2_bmadsign.json \
    results/stageE/fits/E331_sep.json --tag E300+E331_B_sep > "$L/E300+E331_B_sep.log" 2>&1
$PY $F --sessions E300 E331 --variant A $C --tag E300+E331_A_sep > "$L/E300+E331_A_sep.log" 2>&1
wait
