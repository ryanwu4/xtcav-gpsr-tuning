#!/usr/bin/env bash
# Stage E: after the E331 S2E window sims, target builds and real features, run the wide-box-2
# campaign (twobunch-s2e-rl worktree .worktrees/stageE_widebox2, branch stageE-widebox2) on 56
# single-threaded workers (Ryan's budget: <= 64 threads; 8 left for the GPU fit's row-fit workers). ~14 h.
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WT=$TB/.worktrees/stageE_widebox2
busy() { pgrep -f "[s]tageE_s2e_scan.py|[b]uild_targets_variants|[s]tageE_real_features|[s]tageE_targets_queue|[s]tageE_after_targets" > /dev/null; }
while busy; do sleep 60; done
mkdir -p $TB/logs/widebox2_2026-11-02
cd $WT
echo "[$(date +%H:%M)] inputs done, launching widebox2" >> $TB/logs/widebox2_2026-11-02/launcher.log
PYTHONPATH=$WT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  configs/datagen/widebox2_2026-11-02.yaml --workers 56 > $TB/logs/widebox2_2026-11-02/run.log 2>&1
echo "[$(date +%H:%M)] widebox2 exit $?" >> $TB/logs/widebox2_2026-11-02/launcher.log
