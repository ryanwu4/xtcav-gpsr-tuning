#!/usr/bin/env bash
# Stage E: after the E331 target builds, the E331 real features (one process, all streaked runs).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
while pgrep -f "[b]uild_targets_variants|[s]tageE_targets_queue" > /dev/null; do sleep 30; done
PYTHONPATH=$PWD/src MPLBACKEND=Agg OMP_NUM_THREADS=1 nice -n 5 /home/rwu4/miniconda3/envs/slac-rl/bin/python -u \
  scripts/stageE_real_features.py E331_16021 E331_16022 E331_16023 E331_16024 E331_16025 E331_16027 E331_16028 \
  E331_16029 E331_16030 E331_16032 E331_16033 E331_16034 > results/stageE/logs/real_features.log 2>&1
