#!/usr/bin/env bash
# Stage F Phase 0.1c: does the injector bunch length move the BC14 drive compression phase / D-W spacing (L2 wake)?
# 16022 (L1 -19.8, split, L0B -13) with grid beams at 8.2 ps: golden pulses (1.17/1.17) vs long (1.63/1.75).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
G=results/stageF/injector_grid
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=16
for b in E331_d8.2_sw1.17_sd1.17 E331_d8.2_sw1.63_sd1.75 E331_d7.6_sw1.63_sd1.75; do
  nice -n 5 $PY -u scripts/stageF_s2e_probe.py E331_16022 --topology split --l0b -13 --l2=-50:-34:0.5 --nmacro 10000 \
      --beam $G/$b/beam_L0AFEND.h5 --tag _blen_$b > results/stageF/logs/bc14blen_$b.log 2>&1 &
done
wait
