#!/bin/bash
# Stage G from-scratch MFFF model, 200 epochs (Ryan 11-06: cut from 300; restart rather than stop early, so the cosine
# learning-rate schedule anneals fully). Replaces stageG_scratch.sh, stopped at epoch 15 of 300. Same table (the merged
# pool + BC20 block with its own MFFF scaler, made by stageG_scratch_norm.py), same recipe otherwise (lr 1e-4).
# Then: export c_g_scratch_ema, score it on the Bmad probes, and the two streak-bounded fits on GPU 0.
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WG=$TB/.worktrees/stageG_mfff
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
D=2026-11-06
MERGED=processed/xtcav24g_mfff_bc20_P4096_$D
RUN=trained/xtcav24g_mfff_scratch200_$D
export XTCAV_TWOBUNCH_ROOT=$WG
cd $TB
[ -f ${MERGED}s_norm.json ] || { echo "no MFFF-scaler table ${MERGED}s"; exit 1; }
echo "[$(date +%H:%M)] scratch MFFF training start, 200 epochs (GPU 0)"
CUDA_VISIBLE_DEVICES=0 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed ${MERGED}s.h5 \
  --truth-h5 ${MERGED}s_truth.h5 --role-map ${MERGED}_roles.json --epochs 200 --lr 1e-4 --out $RUN \
  > logs/surrogate/train_xtcav24g_mfff_scratch200_$D.log 2>&1 || { echo "[$(date +%H:%M)] scratch training failed"; exit 1; }
echo "[$(date +%H:%M)] scratch done: $(grep "^Best checkpoint" logs/surrogate/train_xtcav24g_mfff_scratch200_$D.log)"
PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_scratch_ema --description "Stage G MFFF-plane model trained from scratch on the re-referenced pool + the BC20 block (C_B3 recipe, 200 epochs)" \
  --out $XG/models/c_g_scratch_ema || { echo "export failed"; exit 1; }
echo "[$(date +%H:%M)] bundle -> $XG/models/c_g_scratch_ema"
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
for p in s2e_probe_E331_fc s2e_probe_E331_frz s2e_probe_E331_gb; do
  PYTHONPATH=$XG/src OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_scratch 2>&1 | grep -v "Warning\|detach" | tail -3
done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
for spec in "E331_G_scratch_vb10|--sessions E331 --variant A" "E300+E331_B_G_scratch_vb10|--sessions E300 E331 --variant B"; do
  tag=${spec%%|*}; args=${spec#*|}
  PYTHONPATH=$XG/src $PY scripts/run_stageE_fit.py $args --model cnf_g_scratch $C --tag "$tag" > "results/stageE/logs/$tag.log" 2>&1
  echo "[$(date +%H:%M)] $tag exit $?"
done
echo "[$(date +%H:%M)] scratch chain done"
