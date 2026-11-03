#!/usr/bin/env bash
# Stage E sign check (11-03): S2E window sims of the 12 streaked E331 runs at the OPPOSITE Bmad TCAV sign to
# the first set (stageE_s2e_queue.sh), same L2 reference and padding; 4 OpenMP threads each (48 threads).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=4
for ds in $(python3 -c "import json; print(' '.join(d for d in json.load(open('results/stageE/l2ref_bc14.json')) if d != 'E331_16035'))"); do
  l2=$(python3 -c "import json; print(json.load(open('results/stageE/l2ref_bc14.json'))['$ds'])")
  nice -n 5 "$PY" -u scripts/stageE_s2e_scan.py "$ds" --l2ref="$l2" --pad 6 --flip-sign > "results/stageE/logs/s2e_flip_$ds.log" 2>&1 &
done
wait
