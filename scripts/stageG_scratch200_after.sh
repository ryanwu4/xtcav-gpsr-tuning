#!/bin/bash
# Stage G: the tail of stageG_scratch200.sh with the from-scratch MFFF model's two fits in parallel (Ryan 11-06 ~15:00):
# E331 fit on GPU 0, joint E300+E331 fit on GPU 1 once the GPU 1 queue (stageG_gpu1_queue.sh) is done. stageG_scratch200.sh's
# bash was killed during training; the training process keeps running and is waited on here. Same export, probe scores
# and fit settings as that script. Exit codes are captured before the log line (echo "$(date) $?" reports date's 0).
#   scripts/stageG_scratch200_after.sh 85617 85812     (training pid, GPU 1 queue bash pid)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WG=$TB/.worktrees/stageG_mfff
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
D=2026-11-06
RUN=trained/xtcav24g_mfff_scratch200_$D
TLOG=logs/surrogate/train_xtcav24g_mfff_scratch200_$D.log
TRAIN_PID=$1
GPU1_PID=$2
export XTCAV_TWOBUNCH_ROOT=$WG
cd $TB
while kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
if [ ! -f $RUN/checkpoints/final_ema.ckpt ] || ! grep -q "^Best checkpoint" $TLOG; then
  echo "[$(date +%H:%M)] scratch training failed: no final_ema.ckpt or Best checkpoint line (see $TB/$TLOG)"; exit 1
fi
echo "[$(date +%H:%M)] scratch done: $(grep "^Best checkpoint" $TLOG)"
PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_scratch_ema --description "Stage G MFFF-plane model trained from scratch on the re-referenced pool + the BC20 block (C_B3 recipe, 200 epochs)" \
  --out $XG/models/c_g_scratch_ema || { echo "[$(date +%H:%M)] export failed"; exit 1; }
echo "[$(date +%H:%M)] bundle -> $XG/models/c_g_scratch_ema"
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
for p in s2e_probe_E331_fc s2e_probe_E331_frz s2e_probe_E331_gb; do
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch 2>&1 | grep -v "Warning\|detach" | tail -3
done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
fit() {  # gpu, tag, session / variant options
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/run_stageE_fit.py $3 --model cnf_g_scratch $C --tag "$2" > "results/stageE/logs/$2.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M)] $2 (GPU $1) exit $rc"
}
fit 0 E331_G_scratch_vb10 "--sessions E331 --variant A" &
(
  while kill -0 $GPU1_PID 2>/dev/null; do sleep 60; done
  echo "[$(date +%H:%M)] GPU 1 free, joint fit starting"
  fit 1 "E300+E331_B_G_scratch_vb10" "--sessions E300 E331 --variant B"
) &
wait
echo "[$(date +%H:%M)] scratch chain done"
