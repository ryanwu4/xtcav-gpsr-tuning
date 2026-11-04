#!/usr/bin/env bash
# Stage F Phase 0.2: per-bunch DL10 / BC11 energies (single-bunch at real arrival phase, and two-bunch) for E331
# runs 16022 (L1 -19.8), 16028 (-21.2), 16023 (-18.1) and the three E300 runs, at L0B -13 (DAQ) and -15 (golden),
# L1 = anchor and anchor +-2 deg. 8 Bmad threads each, 6 in parallel.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
L=results/stageF/logs
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
for spec in "E331_16022 -19.8" "E331_16028 -21.15" "E331_16023 -18.07" "E300_15673 -20.0" "E300_15671 -26.0" "TEST_15668 -23.0"; do
  set -- $spec; ds=$1; a=$2
  l1=$(python3 -c "print(' '.join(f'{$a+d:.2f}' for d in (-2,0,2)))")
  nice -n 5 $PY -u scripts/stageF_bunch_energies.py $ds --l0b -13 -15 --l1 $l1 > $L/energies_$ds.log 2>&1 &
done
wait
