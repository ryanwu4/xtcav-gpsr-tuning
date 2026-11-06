#!/usr/bin/env bash
# Stage G: run the BC20 re-sampling block written by stageG_make_bc20_block.py with the Stage F campaign's runner and
# physics (twobunch-s2e-rl worktree .worktrees/stageF_campaign, bmad-qpad-dev). Impact-T beams are Stage F's (symlinked).
#   scripts/stageG_bc20_run.sh
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WT=$TB/.worktrees/stageF_campaign
OUT=$TB/data/bc20_2026-11-05
[ -f $OUT/manifest.json ] || { echo "no $OUT/manifest.json"; exit 1; }
cd $WT
echo "[$(date +%H:%M)] bc20 start ($(git rev-parse --short HEAD))"
PYTHONPATH=$WT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  $OUT/config.yaml > $OUT/run.log 2>&1
echo "[$(date +%H:%M)] bc20 exit $?"
