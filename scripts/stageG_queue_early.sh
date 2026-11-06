#!/bin/bash
# Stage G, GPU 1, after the early MFFF model trains (stageG_train_early.sh; Ryan 11-05): export it as c_g_early_ema,
# score its bunch lengths on the existing Bmad probes (moments at XTCAVF through each row's own FF stretch), then the
# new fits with the streak bounded +-10 % (Ryan: bounded only): E331 alone and joint B, 3(b) flags as F4 / F5.
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
RUN=$TB/trained/xtcav24g_mfff_early_2026-11-05
LOG=$XG/results/stageF/logs/stageG_train_early.log
export XTCAV_TWOBUNCH_ROOT=$TB/.worktrees/stageG_mfff OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1
until grep -q "early MFFF training exit" $LOG 2>/dev/null; do sleep 120; done
grep -q "exit 0" $LOG || { echo "[$(date +%H:%M)] early training failed; queue stops"; exit 1; }
cd $TB
PYTHONPATH=$XTCAV_TWOBUNCH_ROOT/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $XTCAV_TWOBUNCH_ROOT/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_early_ema --description "Stage G early MFFF-plane model: c_b3w2f_ema reframed to 37 knobs, fine-tuned 40 epochs on the pool re-referenced to MFFF" \
  --out $XG/models/c_g_early_ema || { echo "[$(date +%H:%M)] export failed"; exit 1; }
echo "[$(date +%H:%M)] bundle -> $XG/models/c_g_early_ema"
cd $XG
for p in s2e_probe_E331_fc s2e_probe_E331_frz; do
  PYTHONPATH=$XG/src OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_early 2>&1 | grep -v "Warning\|detach" | tail -3
done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
run() {  # tag, args...
  local tag=$1; shift
  PYTHONPATH=$XG/src $PY scripts/run_stageE_fit.py "$@" $C --tag "$tag" > results/stageE/logs/$tag.log 2>&1
  echo "[$(date +%H:%M)] $tag exit $?"
}
run E331_G_early_vb10 --sessions E331 --variant A --model cnf_g_early
run "E300+E331_B_G_early_vb10" --sessions E300 E331 --variant B --model cnf_g_early
echo "[$(date +%H:%M)] queue done"
