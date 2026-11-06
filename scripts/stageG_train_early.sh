#!/bin/bash
# Stage G early MFFF model (Ryan 11-05): the Stage F warm control (c_b3w2f_ema) reframed to the 37-knob MFFF frame
# (stageG_reframe_cnf.py), fine-tuned on the existing pool re-referenced to MFFF (twobunch-s2e-rl stageG-mfff
# scripts/rereference_pool_mfff.py). GPU 1. 40 epochs at lr 5e-5 (assumption: the output plane changed, so longer
# and faster than the 20-epoch 2e-5 frame-preserving fine-tune; Ryan's ~20-40 epochs). Later fine-tuned on the BC20 block.
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
TAG=xtcav24g_mfff_pool_P4096_2026-11-05
RUN=trained/xtcav24g_mfff_early_2026-11-05
cd $TB
[ -f ${RUN}_reframed/reframed.ckpt ] || { echo "no reframed checkpoint"; exit 1; }
echo "[$(date +%H:%M)] early MFFF training start (GPU 1)"
CUDA_VISIBLE_DEVICES=1 $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml --processed processed/$TAG.h5 \
  --truth-h5 processed/${TAG}_truth.h5 --role-map processed/role_map_ftc_s0_2026-10-16.json \
  --init-ckpt ${RUN}_reframed/reframed.ckpt --epochs 40 --lr 5e-5 --out $RUN > logs/surrogate/train_xtcav24g_mfff_early_2026-11-05.log 2>&1
echo "[$(date +%H:%M)] early MFFF training exit $?: $(grep "^Best checkpoint" logs/surrogate/train_xtcav24g_mfff_early_2026-11-05.log)"
