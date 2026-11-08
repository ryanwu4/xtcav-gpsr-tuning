#!/bin/bash
# Stage G after the 11-06 server crash, with Ryan's 11-07 choices. Same steps as stageG_resume_after_crash.sh (armed by the
# conformal session), except that the old-frame from-scratch model's joint E300 + E331 fit, streak free (E300+E331_B_F3b_f,
# lost on GPU 1 at the crash), runs on GPU 0 alongside the training (~20 + ~50 of 80 GB) instead of last. All on GPU 0:
#   1. waits until the GPU driver answers; refuses to start if the training is already running or GPU 0 has a job;
#   2. resumes the from-scratch MFFF training from last.ckpt (epoch 91) with train.py --resume (facet2-twobunch-cnf branch
#      train-resume); its run.json is kept as run_before_resume.json first, because train.py rewrites it;
#   3. three minutes later starts the old-frame streak-free joint fit;
#   4. after the training: export c_g_scratch_ema and the three Bmad-probe scores, then waits for the old-frame fit (two
#      fits do not fit in 80 GB) and runs the from-scratch MFFF model's E331 fit and then its joint fit (streak bounded).
#   setsid nohup scripts/stageG_resume_parallel.sh >> results/stageF/logs/stageG_resume_after_crash.log 2>&1 < /dev/null &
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
ts() { date '+%m-%d %H:%M'; }
echo "[$(ts)] resume chain (parallel version) started (pid $$), waiting for the GPU driver"
until nvidia-smi -L >/dev/null 2>&1; do sleep 60; done
echo "[$(ts)] GPU driver up: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if pgrep -f "twobunch_cnf.train.*xtcav24g_mfff_scratch200" >/dev/null; then
  echo "[$(ts)] the training is already running elsewhere; exiting"; exit 1
fi
if [ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "[$(ts)] GPU 0 already has a job; exiting"; exit 1
fi
cd $TB
[ -f $RUN/run_before_resume.json ] || cp $RUN/run.json $RUN/run_before_resume.json
echo "[$(ts)] scratch MFFF training resumed from $RUN/checkpoints/last.ckpt (GPU 0)"
$PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed ${MERGED}s.h5 \
  --truth-h5 ${MERGED}s_truth.h5 --role-map ${MERGED}_roles.json --epochs 200 --lr 1e-4 --out $RUN \
  --resume $RUN/checkpoints/last.ckpt > $TLOG 2>&1 &
TRAIN_PID=$!
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
BOUND="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
FREE="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10"
fit() {  # tag, model, options
  $PY scripts/run_stageE_fit.py $3 --model $2 --tag "$1" > "results/stageE/logs/$1.log" 2>&1
  local rc=$?
  echo "[$(ts)] $1 (GPU 0) exit $rc"
}
sleep 180
echo "[$(ts)] old-frame streak-free joint fit starting alongside the training"
fit "E300+E331_B_F3b_f" cnf_f "--sessions E300 E331 --variant B $FREE" &
OLD_FIT_PID=$!
wait $TRAIN_PID
cd $TB
if [ ! -f $RUN/checkpoints/final_ema.ckpt ] || ! grep -q "^Best checkpoint" $TLOG; then
  echo "[$(ts)] scratch training failed: no final_ema.ckpt or Best checkpoint line (see $TB/$TLOG)"; exit 1
fi
echo "[$(ts)] scratch done: $(grep "^Best checkpoint" $TLOG)"
PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_scratch_ema --description "Stage G MFFF-plane model trained from scratch on the re-referenced pool + the BC20 block (C_B3 recipe, 200 epochs)" \
  --out $XG/models/c_g_scratch_ema || { echo "[$(ts)] export failed"; exit 1; }
echo "[$(ts)] bundle -> $XG/models/c_g_scratch_ema"
cd $XG
for p in s2e_probe_E331_fc s2e_probe_E331_frz s2e_probe_E331_gb; do
  OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch 2>&1 | grep -v "Warning\|detach" | tail -3
done
wait $OLD_FIT_PID
fit E331_G_scratch_vb10 cnf_g_scratch "--sessions E331 --variant A $BOUND"
fit "E300+E331_B_G_scratch_vb10" cnf_g_scratch "--sessions E300 E331 --variant B $BOUND"
echo "[$(ts)] resume chain done"
