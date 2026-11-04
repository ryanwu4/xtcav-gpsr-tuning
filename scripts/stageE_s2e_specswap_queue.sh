#!/usr/bin/env bash
# Stage E S2E window sims v2 (Ryan 11-03, after the audit): the 12 streaked E331 runs with the Q0D / Q2D supplies
# swapped (stageE_s2e_scan.py --spectrometer-swap), physical (label) TCAV sign, same L2 reference and padding as the
# first set; 4 OpenMP threads each (48 threads). Then the real features with the fit targets' row convention and
# the step selection against them (stageE_step_select.py --v2).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
PYR=/home/rwu4/miniconda3/envs/slac-rl/bin/python
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=4
for ds in $(python3 -c "import json; print(' '.join(d for d in json.load(open('results/stageE/l2ref_bc14.json')) if d != 'E331_16035'))"); do
  l2=$(python3 -c "import json; print(json.load(open('results/stageE/l2ref_bc14.json'))['$ds'])")
  nice -n 5 "$PY" -u scripts/stageE_s2e_scan.py "$ds" --l2ref="$l2" --pad 6 --spectrometer-swap > "results/stageE/logs/s2e_specswap_$ds.log" 2>&1 &
done
OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src nice -n 5 "$PYR" scripts/stageE_real_features.py --rowref2 \
    $(python3 -c "import json; print(' '.join(d for d in json.load(open('results/stageE/l2ref_bc14.json')) if d != 'E331_16035'))") \
    > results/stageE/logs/real_features_rowref2.log 2>&1
wait
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 PYTHONPATH=$PWD/src "$PYR" scripts/stageE_step_select.py --v2 > results/stageE/logs/step_select_v2.log 2>&1
