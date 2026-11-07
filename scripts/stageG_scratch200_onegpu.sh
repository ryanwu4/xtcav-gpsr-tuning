#!/bin/bash
# Stage G: replaces stageG_scratch200_after.sh (Ryan 11-06 ~17:15: from Saturday morning every GPU job runs on GPU 0 and
# GPU 1 stays free, until he says otherwise). Waits for the from-scratch MFFF training (pid passed in), exports
# c_g_scratch_ema, scores the three Bmad probes, then runs the E331 fit and after it the joint E300 + E331 fit, both on
# GPU 0 (each fit needs ~50 GB of the 80 GB, so they cannot share the GPU). Same export, probe scores and fit settings as
# stageG_scratch200_after.sh. Started detached (setsid nohup) so it survives the Claude session.
#   setsid nohup scripts/stageG_scratch200_onegpu.sh 85617 >> results/stageF/logs/stageG_scratch200_after.log 2>&1 < /dev/null &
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
export CUDA_VISIBLE_DEVICES=0 XTCAV_TWOBUNCH_ROOT=$WG
echo "[$(date +%H:%M)] one-GPU chain started (pid $$), waiting for training pid $TRAIN_PID"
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
  OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch 2>&1 | grep -v "Warning\|detach" | tail -3
done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
fit() {  # tag, session / variant options
  $PY scripts/run_stageE_fit.py $2 --model cnf_g_scratch $C --tag "$1" > "results/stageE/logs/$1.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M)] $1 (GPU 0) exit $rc"
}
fit E331_G_scratch_vb10 "--sessions E331 --variant A"
fit "E300+E331_B_G_scratch_vb10" "--sessions E300 E331 --variant B"
echo "[$(date +%H:%M)] scratch chain done"
