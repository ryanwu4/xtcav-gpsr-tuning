#!/usr/bin/env bash
# Run scripts/stageG_slicebpm_collimator.py for one or more campaign folders under data/, side by side, on the clean
# env (as stageG_campaign_run_cleanenv.sh), under the shared campaign flock (one Bmad campaign at a time).
#   scripts/stageG_slicebpm_collimator_run.sh s2e_slicebpm_E331_2026-12-03 s2e_slicebpm_E300_2026-12-03
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
WT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_energyfb
export FACET2_S2E_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake
export PATH=/home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean/bin:$PATH
export PYTHONPATH=$WT/src:$FACET2_S2E_ROOT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -s unlimited
cd $WT
exec flock $XG/results/stageG/logs/nolatent_queue/campaign.lock bash -c '
  for n in "$@"; do
    echo "[$(date +%H:%M)] $n start"
    nice -n 10 python -u '"$XG"'/scripts/stageG_slicebpm_collimator.py run $n > '"$XG"'/data/$n/run.log 2>&1 &
  done
  wait
  echo "[$(date +%H:%M)] all exit"' _ "$@"
