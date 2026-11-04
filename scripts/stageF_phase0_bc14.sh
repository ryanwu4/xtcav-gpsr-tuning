#!/usr/bin/env bash
# Stage F Phase 0.1: BC14 per-bunch compression phases in S2E vs topology / L0B / L1 / delay.
# 12 probes x 8 Bmad threads (96 threads), L2 -44..-24 deg in 0.5, 1e4 macroparticles.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
L=results/stageF/logs
B=results/stageE/injector
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
R="--l2=-44:-24:0.5 --nmacro 10000"
run() { tag=$1; shift; nice -n 5 $PY -u scripts/stageF_s2e_probe.py "$@" $R --tag $tag > $L/bc14_$tag.log 2>&1 & }
run _16022_single_l0b15 E331_16022 --topology single --l0b -15
run _16022_single E331_16022 --topology single --l0b -13
run _16022_split E331_16022 --topology split --l0b -13
run _16022_split_l1m2 E331_16022 --topology split --l0b -13 --l1-abs -21.8
run _16022_split_l1p2 E331_16022 --topology split --l0b -13 --l1-abs -17.8
run _16022_split_d7.9 E331_16022 --topology split --l0b -13 --beam $B/sep7.9ps/beam_L0AFEND.h5
run _16022_split_d10.3 E331_16022 --topology split --l0b -13 --beam $B/sep10.3ps/beam_L0AFEND.h5
run _15668_single TEST_15668 --topology single --l0b -13
run _15668_split TEST_15668 --topology split --l0b -13
run _15673_split E300_15673 --topology split --l0b -13
run _15671_split E300_15671 --topology split --l0b -13
run _16028_split E331_16028 --topology split --l0b -13
wait
