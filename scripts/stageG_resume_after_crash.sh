#!/bin/bash
# Stage G after the 11-06 server crash (Fri ~21:20; rebooted Sat 10:53 on kernel 7.0.0-42 without an NVIDIA module).
# Waits until the GPU driver answers, then on GPU 0 only (GPU rule, Ryan 11-06):
#   1. resumes the from-scratch MFFF training from last.ckpt (= epoch 91, the best so far; train.py --resume restores
#      weights, optimizer, learning-rate schedule and epoch; the EMA restarts from the resumed weights, and with decay
#      0.999 at ~349 steps per epoch it forgets the restart within ~3 epochs of the remaining 108);
#   2. the rest of stageG_scratch200_onegpu.sh: export c_g_scratch_ema, the three Bmad-probe scores, the E331 fit and
#      the joint E300 + E331 fit (both streak bounded);
#   3. the old-frame from-scratch model's joint E300 + E331 fit, streak free (E300+E331_B_F3b_f), which was running on
#      GPU 1 at the crash; re-run from the start on GPU 0.
# Refuses to start if the training is already running or GPU 0 is busy (another session resumed it).
#   setsid nohup scripts/stageG_resume_after_crash.sh >> results/stageF/logs/stageG_resume_after_crash.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WG=$TB/.worktrees/stageG_mfff
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
D=2026-11-06
MERGED=processed/xtcav24g_mfff_bc20_P4096_$D
RUN=trained/xtcav24g_mfff_scratch200_$D
TLOG=logs/surrogate/train_xtcav24g_mfff_scratch200_${D}_resume.log
export CUDA_VISIBLE_DEVICES=0 XTCAV_TWOBUNCH_ROOT=$WG
echo "[$(date '+%m-%d %H:%M')] resume chain started (pid $$), waiting for the GPU driver"
until nvidia-smi -L >/dev/null 2>&1; do sleep 60; done
echo "[$(date '+%m-%d %H:%M')] GPU driver up: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if pgrep -f "twobunch_cnf.train.*xtcav24g_mfff_scratch200" >/dev/null; then
  echo "[$(date '+%m-%d %H:%M')] the training is already running elsewhere; exiting"; exit 1
fi
if [ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "[$(date '+%m-%d %H:%M')] GPU 0 already has a job; exiting"; exit 1
fi
cd $TB
echo "[$(date '+%m-%d %H:%M')] scratch MFFF training resumed from $RUN/checkpoints/last.ckpt (GPU 0)"
$PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed ${MERGED}s.h5 \
  --truth-h5 ${MERGED}s_truth.h5 --role-map ${MERGED}_roles.json --epochs 200 --lr 1e-4 --out $RUN \
  --resume $RUN/checkpoints/last.ckpt > $TLOG 2>&1
if [ ! -f $RUN/checkpoints/final_ema.ckpt ] || ! grep -q "^Best checkpoint" $TLOG; then
  echo "[$(date '+%m-%d %H:%M')] scratch training failed: no final_ema.ckpt or Best checkpoint line (see $TB/$TLOG)"; exit 1
fi
echo "[$(date '+%m-%d %H:%M')] scratch done: $(grep "^Best checkpoint" $TLOG)"
PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_scratch_ema --description "Stage G MFFF-plane model trained from scratch on the re-referenced pool + the BC20 block (C_B3 recipe, 200 epochs)" \
  --out $XG/models/c_g_scratch_ema || { echo "[$(date '+%m-%d %H:%M')] export failed"; exit 1; }
echo "[$(date '+%m-%d %H:%M')] bundle -> $XG/models/c_g_scratch_ema"
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
for p in s2e_probe_E331_fc s2e_probe_E331_frz s2e_probe_E331_gb; do
  OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch 2>&1 | grep -v "Warning\|detach" | tail -3
done
BOUND="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
FREE="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
fit() {  # tag, model, options
  $PY scripts/run_stageE_fit.py $3 --model $2 --tag "$1" > "results/stageE/logs/$1.log" 2>&1
  echo "[$(date '+%m-%d %H:%M')] $1 (GPU 0) exit $?"
}
fit E331_G_scratch_vb10 cnf_g_scratch "--sessions E331 --variant A $BOUND"
fit "E300+E331_B_G_scratch_vb10" cnf_g_scratch "--sessions E300 E331 --variant B $BOUND"
fit "E300+E331_B_F3b_f" cnf_f "--sessions E300 E331 --variant B $FREE"
echo "[$(date '+%m-%d %H:%M')] resume chain done"
