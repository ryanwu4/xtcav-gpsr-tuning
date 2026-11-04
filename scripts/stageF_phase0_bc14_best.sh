#!/usr/bin/env bash
# Stage F Phase 0.1e: BC14 per-bunch probes with the TCAV0-matched injector beams (anchor for the end-to-end scans).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
G=results/stageF/injector_grid
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=16
nice -n 5 $PY -u scripts/stageF_s2e_probe.py E331_16022 --topology split --l0b -13 --l2=-48:-34:0.5 --nmacro 10000 \
    --beam $G/E331_best_d8.16_sw1.86_sd2.24/beam_L0AFEND.h5 --tag _best > results/stageF/logs/bc14best_16022.log 2>&1 &
nice -n 5 $PY -u scripts/stageF_s2e_probe.py TEST_15668 --topology split --l0b -13 --l2=-56:-34:0.5 --nmacro 10000 \
    --beam $G/E300_best_d11.15_sw1.55_sd2.10/beam_L0AFEND.h5 --tag _best > results/stageF/logs/bc14best_15668.log 2>&1 &
wait
