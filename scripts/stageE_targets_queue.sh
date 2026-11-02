#!/usr/bin/env bash
# Stage E: E331 targets (image cut on by default, row reference from the TCAV-off run 16035,
# 16035 itself with unpooled off images), 6 builds at a time (single-threaded each).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export PYTHONPATH=$PWD/src MPLBACKEND=Agg OMP_NUM_THREADS=1
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
build() {
  extra=""
  [ "$1" = 16035 ] && extra="--off-pool 0"
  nice -n 5 "$PY" scripts/build_targets_variants.py --variant clean --dataset "E331_$1" \
    --row-ref-from E331_16035 $extra > "results/stageE/logs/targets_E331_$1.log" 2>&1
}
export -f build
export PY
printf "%s\n" 16021 16022 16023 16024 16025 16027 16028 16029 16030 16032 16033 16034 16035 | xargs -P 6 -I{} bash -c 'build {}'
