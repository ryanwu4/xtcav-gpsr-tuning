#!/usr/bin/env bash
# Stage E: S2E window sims of the 13 E331 runs in parallel (4 OpenMP threads each, <= 52 threads),
# L2 reference from each run's real BC14 BLEN plateau mapped to the S2E BC14 peak (-33.0 deg;
# results/stageE/l2ref_bc14.json), scan padded 6 steps (1.5 deg) at both ends.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=4
mkdir -p results/stageE/logs
for ds in $(python3 -c "import json; print(' '.join(json.load(open('results/stageE/l2ref_bc14.json'))))"); do
  l2=$(python3 -c "import json; print(json.load(open('results/stageE/l2ref_bc14.json'))['$ds'])")
  nice -n 5 "$PY" -u scripts/stageE_s2e_scan.py "$ds" --l2ref="$l2" --pad 6 > "results/stageE/logs/s2e_$ds.log" 2>&1 &
done
wait
