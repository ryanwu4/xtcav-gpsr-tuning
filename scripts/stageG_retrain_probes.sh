#!/bin/bash
# Stage G retraining (Ryan 11-09): fine-tune the from-scratch MFFF model (c_g_scratch_ema) on its training table plus
# every finished Bmad probe with MFFF beams, the known-answer states held out (truth B's probe is left out, the BC20
# fit's fitted point = truth A is marked held out), 30 epochs. Recipe = the BC20 fine-tune's (c_b3_ema config,
# --init-ckpt, lr 2e-5, cosine to lr/100; the checkpoint's scaler is kept). Pipeline mapped 11-09 (log 11-09 13:00).
#   prep   (CPU, <= 4 cores beside a Bmad probe): link the probes into twobunch-s2e-rl/data, preprocess them into one
#          table (MFFF frame), its truth table, merge with the base table (stageG_merge_probes.py)
#   train  (GPU 0; waits for prep): train, export the bundle c_g_probe_ema
#   scripts/stageG_retrain_probes.sh prep|train
set -u
STEP=$1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WG=$TB/.worktrees/stageG_mfff
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
D=2026-11-09
BASE=processed/xtcav24g_mfff_bc20_P4096_2026-11-06
PT=processed/probes_mfff_P4096_$D
AUG=processed/xtcav24g_mfff_bc20_probes_P4096_$D
INIT=$TB/trained/xtcav24g_mfff_scratch200_2026-11-06/checkpoints/final_ema.ckpt
RUN=trained/xtcav24g_mfff_scratch_probes_$D
STAMP=$XG/results/stageG/queue/done/retrain_prep
export XTCAV_TWOBUNCH_ROOT=$WG
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $TB
if [ $STEP = prep ]; then
  [ -f $STAMP ] && { log "prep already done"; exit 0; }
  # finished probes with MFFF beams, except truth B (known answer) and the old-frame probes (XTCAVF beams only)
  P=()
  for d in $XG/data/s2e_probe_E331_*; do
    p=$(basename $d)
    [ $p = s2e_probe_E331_tB ] && continue
    ls $d/sample_00000_MFFF.h5 > /dev/null 2>&1 || continue
    grep -q "^Done:" $d/run.log 2>/dev/null || { log "$p not finished, left out"; continue; }
    [ -e data/$p ] || ln -s $d data/$p
    P+=($p)
  done
  PROBES=$(IFS=,; echo "${P[*]}")
  log "prep: ${#P[@]} probes: $PROBES"
  PYTHONPATH=$WG/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY -m twobunch_s2e_rl.surrogate.preprocess --subdir $PROBES \
    --sweep-set xtcav24g_mfff --treaty-point MFFF --transmission per_sample --P 4096 --out $PT.h5 \
    > logs/surrogate/preprocess_probes_mfff_$D.log 2>&1 || { log "preprocess failed"; exit 1; }
  log "preprocess: $(tail -1 logs/surrogate/preprocess_probes_mfff_$D.log)"
  PYTHONPATH=$WG/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY $WG/scripts/build_truth_table_2026-10-21.py --table $PT.h5 \
    --workers 3 --treaty-point MFFF > logs/surrogate/truth_probes_mfff_$D.log 2>&1 || { log "truth table failed"; exit 1; }
  log "truth table: $(tail -1 logs/surrogate/truth_probes_mfff_$D.log)"
  PYTHONPATH=$WG/src CUDA_VISIBLE_DEVICES="" $PY $XG/scripts/stageG_merge_probes.py --base ${BASE}s.h5 --base-roles ${BASE}_roles.json \
    --probes $PT.h5 --hold s2e_probe_E331_gb:gb --out $AUG.h5 || { log "merge failed"; exit 1; }
  touch $STAMP
  log "prep done"
elif [ $STEP = train ]; then
  for i in $(seq 1 360); do [ -f $STAMP ] && break; sleep 60; done
  [ -f $STAMP ] || { log "no prep after 6 h"; exit 1; }
  log "fine-tune start (GPU 0)"
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed $AUG.h5 \
    --truth-h5 ${AUG}_truth.h5 --role-map ${AUG}_roles.json --init-ckpt $INIT --epochs 30 --lr 2e-5 --out $RUN \
    > logs/surrogate/train_xtcav24g_mfff_scratch_probes_$D.log 2>&1 || { log "training failed"; exit 1; }
  log "fine-tune done: $(grep '^Best checkpoint' logs/surrogate/train_xtcav24g_mfff_scratch_probes_$D.log)"
  grep -E "warm-started|pair_source|t_two_part" logs/surrogate/train_xtcav24g_mfff_scratch_probes_$D.log | head -5
  PYTHONPATH=$WG/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
    --segment-spec $WG/configs/segment/segment_mfff_xtcavf.json --knob-meta $XG/configs/knob_meta_stageG.yaml \
    --name c_g_probe_ema --description "Stage G from-scratch MFFF model (c_g_scratch_ema) fine-tuned 30 epochs on the pool + BC20 block + the MFFF Bmad probe rows, known-answer states held out (Ryan 11-09)" \
    --out $XG/models/c_g_probe_ema || { log "export failed"; exit 1; }
  log "bundle -> $XG/models/c_g_probe_ema"
else
  echo "usage: $0 prep|train"; exit 2
fi
