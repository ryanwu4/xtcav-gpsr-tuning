#!/usr/bin/env bash
# Stage D3 target-rule comparison: after the settle1 refits, rescore and refit J_win on the
# image-cut targets (targets_rowref_clean_streak0.6.npz), one restart per GPU.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
LOG=${LOG:-results/stageD3/queue4}
mkdir -p "$LOG"
PY="$HOME/miniconda3/envs/slac-rl/bin/python"
export PYTHONPATH=$PWD/src
while pgrep -f "run_stageD3_fit.py --arms J_win --restarts 1.*--targets-tag settle1" > /dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/run_stageD3_fit.py --arms J_win --restarts 1 --targets-tag streak0.6 > "$LOG/refit_streak_s0.log" 2>&1 &
( CUDA_VISIBLE_DEVICES=0 "$PY" scripts/stageD3_settle_rescore.py streak0.6 N_full J_win > "$LOG/rescore_streak.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_stageD3_fit.py --arms J_win --restarts 1 --seed0 1 --targets-tag streak0.6 > "$LOG/refit_streak_s1.log" 2>&1 ) &
wait
