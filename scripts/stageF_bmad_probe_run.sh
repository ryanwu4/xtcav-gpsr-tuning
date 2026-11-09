#!/usr/bin/env bash
# Stage F: run an S2E probe written by stageF_make_bmad_probe.py with the Stage F campaign's runner and physics
# (twobunch-s2e-rl worktree .worktrees/stageF_campaign, bmad-qpad-dev), reusing the campaign's pinned L0AF reference.
#   scripts/stageF_bmad_probe_run.sh s2e_probe_E331_fc
set -u
NAME=$1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WT=$TB/.worktrees/stageF_campaign
OUT=$XG/data/$NAME
[ -f $OUT/manifest.json ] || { echo "no $OUT/manifest.json"; exit 1; }
[ -f $OUT/l0af_reference.json ] || cp $TB/data/stageF_2026-11-04/l0af_reference.json $OUT/
cd $WT
echo "[$(date +%H:%M)] $NAME start ($(git rev-parse --short HEAD))"
# FACET2_S2E_SRC (optional): a FACET2-S2E checkout's src/ ahead of the installed one, with FACET2_S2E_ROOT set to the
# checkout (11-08: the main checkout was pulled to 88841b6, which needs facet2_daq; the probes so far ran 361671f)
PYTHONPATH=$WT/src${FACET2_S2E_SRC:+:$FACET2_S2E_SRC} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  $OUT/config.yaml > $OUT/run.log 2>&1
echo "[$(date +%H:%M)] $NAME exit $?"
