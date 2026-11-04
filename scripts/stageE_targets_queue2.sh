#!/usr/bin/env bash
# Stage E targets v2 (Ryan 11-03, after the audit): row correction only where a step-matched TCAV-off reference
# exists. Runs at 16035's setpoint (L1 -19, PSDL 126.2): 16021, 16022 -> 16035's per-step references matched by
# scan distance from the BC14 centre (variant matched); 16035 itself -> its own per-step references; all other
# runs -> no row correction (variant none; the model skips its row correction on those rows too).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
export PYTHONPATH=$PWD/src MPLBACKEND=Agg OMP_NUM_THREADS=1
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
build() {
  case "$1" in
    16021|16022) args="--variant matched --row-ref-from E331_16035" ;;
    16035) args="--variant matched --row-ref-from E331_16035 --off-pool 0" ;;
    *) args="--variant none" ;;
  esac
  nice -n 5 "$PY" scripts/build_targets_variants.py --dataset "E331_$1" $args > "results/stageE/logs/targets2_E331_$1.log" 2>&1
}
export -f build
export PY
printf "%s\n" 16021 16022 16023 16024 16025 16027 16028 16029 16030 16032 16033 16034 16035 | xargs -P 13 -I{} bash -c 'build {}'
