#!/usr/bin/env bash
# Stage E (Ryan 11-03 late: is the L1 cap inconsistent or insufficient?): the audit's check, separation-only
# probe with the E331 L1 session offset held at -4 and -6 deg (beyond the audit's +-1.5 deg bound) and the
# charge held at 2150 pC. Starts after the charge-held probe (CPU budget), 16 threads each.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
L=results/stageE/logs
while [ ! -f results/stageE/sep_probe/phys_base_qhold.png ]; do sleep 60; done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 PYTHONPATH=$PWD/src
for v in -4 -6; do
  nice -n 5 $PY scripts/stageE_sep_probe.py --arm phys --init baseline --freeze distgen:total_charge:value \
      --l1-session $v --tag phys_base_qhold_l1${v} > $L/sep_probe_phys_base_qhold_l1${v}.log 2>&1 &
done
wait
