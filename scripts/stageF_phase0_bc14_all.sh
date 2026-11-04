#!/usr/bin/env bash
# Stage F Phase 0.1b: split-topology BC14 per-bunch probes for all 12 E331 streaked runs at their own L1 anchor
# and PSDL-selected beam (L0B -13), extended L2 range -56..-34 (phi_eq ~ -47..-28) so the witness peak is inside.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
L=results/stageF/logs
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=7
for r in 16021 16022 16023 16024 16025 16027 16028 16029 16030 16032 16033 16034; do
  nice -n 5 $PY -u scripts/stageF_s2e_probe.py E331_$r --topology split --l0b -13 --l2=-56:-34:0.5 --nmacro 10000 \
      --tag _all_split > $L/bc14all_$r.log 2>&1 &
done
wait
