#!/usr/bin/env bash
# Stage F Phase 0.2 (E300 part): the golden 1e4 input beam has 2492 witness particles -> 2000 per bunch.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
for spec in "E300_15673 -20.0" "E300_15671 -26.0" "TEST_15668 -23.0"; do
  set -- $spec; ds=$1; a=$2
  l1=$(python3 -c "print(' '.join(f'{$a+d:.2f}' for d in (-2,0,2)))")
  nice -n 5 $PY -u scripts/stageF_bunch_energies.py $ds --nmacro 2000 --l0b -13 -15 --l1 $l1 > results/stageF/logs/energies_$ds.log 2>&1 &
done
wait
