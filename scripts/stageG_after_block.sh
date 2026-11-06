#!/bin/bash
# Stage G, after the BC20 block (data/bc20_2026-11-05; Ryan 11-05): preprocess it at MFFF, its full-particle truth,
# merge with the re-centred re-referenced pool (explicit roles: block rows take their Stage F base row's), then
# fine-tune the early MFFF model on GPU 1 (C_B3 fine-tune recipe: 20 epochs, lr 2e-5), export c_g_bc20_ema, score
# it on the Bmad probes and run the bounded fits. Last: the c_f bounded pair that the F5 queue had queued on GPU 1
# (stopped 11-05 so the MFFF work preempts it).
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WG=$TB/.worktrees/stageG_mfff
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
D=2026-11-06
BLOCK=processed/bc20_mfff_P4096_$D
POOL=processed/xtcav24g_mfff_pool_P4096_2026-11-05c
MERGED=processed/xtcav24g_mfff_bc20_P4096_$D
EARLY=$TB/trained/xtcav24g_mfff_early_2026-11-05
RUN=trained/xtcav24g_mfff_bc20_$D
export XTCAV_TWOBUNCH_ROOT=$WG
cd $TB
until grep -q "^Done:" data/bc20_2026-11-05/run.log 2>/dev/null; do sleep 120; done
echo "[$(date +%H:%M)] block: $(grep "^Done:" data/bc20_2026-11-05/run.log)"
PYTHONPATH=$WG/src OMP_NUM_THREADS=1 $PY -m twobunch_s2e_rl.surrogate.preprocess --subdir bc20_2026-11-05 \
  --sweep-set xtcav24g_mfff --treaty-point MFFF --transmission per_sample --P 4096 --out $BLOCK.h5 \
  > logs/surrogate/preprocess_bc20_mfff_$D.log 2>&1 || { echo "preprocess failed"; exit 1; }
echo "[$(date +%H:%M)] block table: $(grep "^Wrote" logs/surrogate/preprocess_bc20_mfff_$D.log)"
PYTHONPATH=$WG/src OMP_NUM_THREADS=1 $PY $WG/scripts/build_truth_table_2026-10-21.py --table $BLOCK.h5 --workers 100 \
  --treaty-point MFFF || { echo "truth failed"; exit 1; }
$PY $XG/scripts/stageG_merge_bc20.py --pool $POOL.h5 --block $BLOCK.h5 --block-manifest data/bc20_2026-11-05/manifest.json \
  --early-role-map processed/role_map_ftc_s0_2026-10-16.json --out $MERGED.h5 || { echo "merge failed"; exit 1; }
until grep -q "queue done\|failed\|queue stops" $XG/results/stageF/logs/stageG_queue_early.log 2>/dev/null; do sleep 120; done
echo "[$(date +%H:%M)] GPU 1 free (early queue: $(tail -1 $XG/results/stageF/logs/stageG_queue_early.log))"
[ -f $EARLY/checkpoints/final_ema.ckpt ] || { echo "no early MFFF checkpoint"; exit 1; }
echo "[$(date +%H:%M)] fine-tune start (GPU 1)"
CUDA_VISIBLE_DEVICES=1 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $MERGED.h5 \
  --truth-h5 ${MERGED}_truth.h5 --role-map ${MERGED}_roles.json --init-ckpt $EARLY/checkpoints/final_ema.ckpt \
  --epochs 20 --lr 2e-5 --out $RUN > logs/surrogate/train_xtcav24g_mfff_bc20_$D.log 2>&1 || { echo "fine-tune failed"; exit 1; }
echo "[$(date +%H:%M)] fine-tune done: $(grep "^Best checkpoint" logs/surrogate/train_xtcav24g_mfff_bc20_$D.log)"
PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
  --name c_g_bc20_ema --description "Stage G MFFF-plane model: c_g_early_ema fine-tuned 20 epochs on the re-referenced pool + the 3000-row BC20 block" \
  --out $XG/models/c_g_bc20_ema || { echo "export failed"; exit 1; }
echo "[$(date +%H:%M)] bundle -> $XG/models/c_g_bc20_ema"
cd $XG
export OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1
for p in s2e_probe_E331_fc s2e_probe_E331_frz; do
  PYTHONPATH=$XG/src OMP_NUM_THREADS=4 $PY scripts/stageF_probe_moments.py $p --model cnf_g_bc20 2>&1 | grep -v "Warning\|detach" | tail -3
done
C="--e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
run() {  # tag, args...
  local tag=$1; shift
  PYTHONPATH=$XG/src $PY scripts/run_stageE_fit.py "$@" $C --tag "$tag" > results/stageE/logs/$tag.log 2>&1
  echo "[$(date +%H:%M)] $tag exit $?"
}
run E331_G_bc20_vb10 --sessions E331 --variant A --model cnf_g_bc20
run "E300+E331_B_G_bc20_vb10" --sessions E300 E331 --variant B --model cnf_g_bc20
# the c_f bounded pair (old frame) that queue F5 held on GPU 1
unset XTCAV_TWOBUNCH_ROOT
until grep -q "bundle -> .*/models/c_f_ema\$" results/stageF/logs/after_campaign.log 2>/dev/null; do sleep 300; done
run E331_F3b_f_vb10 --sessions E331 --variant A --model cnf_f
run "E300+E331_B_F3b_f_vb10" --sessions E300 E331 --variant B --model cnf_f
echo "[$(date +%H:%M)] stage G chain done"
