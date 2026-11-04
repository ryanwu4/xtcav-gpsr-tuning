#!/usr/bin/env bash
# Stage E separation feasibility probe (Ryan 11-03): 2 arms x 2 inits, CPU, 12 threads each (48).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 PYTHONPATH=$PWD/src
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
L=results/stageE/logs
for arm in phys loose; do
  nice -n 5 $PY scripts/stageE_sep_probe.py --arm $arm --init baseline --tag ${arm}_base > $L/sep_probe_${arm}_base.log 2>&1 &
  nice -n 5 $PY scripts/stageE_sep_probe.py --arm $arm --init results/stageE/fits/E331_v2.json --tag ${arm}_v2 > $L/sep_probe_${arm}_v2.log 2>&1 &
done
wait
