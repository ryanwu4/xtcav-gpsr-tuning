#!/usr/bin/env bash
# Stage F campaign launch (Ryan 11-04: box as shown, phi_eq pooling after the topology check, 50 % injector region).
# twobunch-s2e-rl branch stageF-campaign (worktree .worktrees/stageF_campaign), config stageF_2026-11-04.yaml:
# 4951 Bmad rows / 451 Impact-T, 110 workers (the two GPU fits keep ~12 CPU threads).
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WT=$TB/.worktrees/stageF_campaign
mkdir -p $TB/logs/stageF_2026-11-04
cd $WT
echo "[$(date +%H:%M)] launching stageF_2026-11-04 ($(git rev-parse --short HEAD))" >> $TB/logs/stageF_2026-11-04/launcher.log
PYTHONPATH=$WT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  configs/datagen/stageF_2026-11-04.yaml --workers 110 > $TB/logs/stageF_2026-11-04/run.log 2>&1
echo "[$(date +%H:%M)] stageF_2026-11-04 exit $?" >> $TB/logs/stageF_2026-11-04/launcher.log
