#!/usr/bin/env bash
# Stage F Phase 0.1d: how much of the model's BC14 drive compression phase (-33.4 deg eq) is set by wakes / CSR?
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=16
for v in "nowakes --no-wakes" "nocsr --no-csr" "nowakes_nocsr --no-wakes --no-csr"; do
  set -- $v; tag=$1; shift
  nice -n 5 $PY -u scripts/stageF_s2e_probe.py E331_16022 --topology split --l0b -13 --l2=-50:-24:0.5 --nmacro 10000 \
      "$@" --tag _$tag > results/stageF/logs/bc14coll_$tag.log 2>&1 &
done
wait
