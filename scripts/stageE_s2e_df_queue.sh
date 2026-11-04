#!/usr/bin/env bash
# Stage E charge-ratio test (Ryan 11-03 late): Bmad S2E at nominal E331 settings but with a 35 % witness
# (drive_fraction 0.65; real clean-lobe witness fraction 0.30-0.43 vs golden 0.25). Impact-T beams for the
# 8.8 and 10.3 ps separations (1 thread each), then the full scans of 16022 / 16023 / 16033 with the swapped
# spectrometer supplies, 4 Bmad threads each (CPU next to queue 9: ~40 + 12 threads).
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
L=results/stageE/logs
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg
OMP_NUM_THREADS=1 nice -n 5 $PY scripts/stageE_injector_beams.py --drive-fraction 0.65 --seps 8.8 10.3 \
    > $L/injector_df0.65.log 2>&1 || exit 1
for ds in E331_16022 E331_16023 E331_16033; do
  l2=$(python3 -c "import json; print(json.load(open('results/stageE/l2ref_bc14.json'))['$ds'])")
  BMAD_OMP_THREADS=4 nice -n 5 "$PY" -u scripts/stageE_s2e_scan.py "$ds" --l2ref="$l2" --pad 6 --spectrometer-swap \
      --beam-tag _df0.65 > "$L/s2e_df0.65_$ds.log" 2>&1 &
done
wait
