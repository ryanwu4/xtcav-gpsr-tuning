#!/bin/bash
# Stage E, after the wide-box-2 campaign (twobunch-s2e-rl data/widebox2_2026-11-02): the Stage D2 recipe
# (stageD2_after_widebox.sh) one box wider. Merged 4096-particle table (C_B3's six campaigns + widebox +
# widebox2, union frame ...inj12+...inj12w+xtcav23w2_l0b2_inj12w2) and its full-particle truth; c_b3w_ema
# (the D2 fine-tune checkpoint, Ryan 11-02) widened to that frame; C_B3's fine-tune recipe on the merged
# table; export as a fit-only bundle (xtcav-gpsr-tuning/models/c_b3w2_ema). GPU 0, <= 56 CPU workers.
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
WT=$TB/.worktrees/stageE_widebox2          # union sweep sets (branch stageE-widebox2); data -> ../../data
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
TAG=xtcav23ew2_inj_cov_sw_wb_wb2_P4096_2026-11-03
RUN=trained/xtcav23ew2_C_B3w2_2026-11-03
C_B3W=$TB/trained/xtcav23ew_C_B3w_2026-10-30/checkpoints/final_ema.ckpt
GPU=${GPU:-0}
cd $TB
until grep -q "^Done:" logs/widebox2_2026-11-02/run.log 2>/dev/null; do sleep 120; done
echo "[$(date +%H:%M)] widebox2: $(tail -n 1 logs/widebox2_2026-11-02/run.log)"
mkdir -p logs/surrogate
PYTHONPATH=$WT/src OMP_NUM_THREADS=1 nice -n 10 $PY -m twobunch_s2e_rl.surrogate.preprocess \
  --subdir xtcav23_full,xtcav23_pilot,injector_full,injector_topup,injector_cov_2026-10-16,compress_sweeps_2026-10-21,widebox_2026-10-30,widebox2_2026-11-02 \
  --sweep-set xtcav23e_l0b2_inj12+xtcav23w_l0b2_inj12w+xtcav23w2_l0b2_inj12w2 --treaty-point XTCAVF --transmission per_sample --P 4096 \
  --allow-fixed-mismatch num_macro_particles \
  --campaign-json xtcav23_full=results/1_datagen/injector_pilot_2026-10-14/campaign_backfill/xtcav23_full.json \
  --campaign-json xtcav23_pilot=results/1_datagen/injector_pilot_2026-10-14/campaign_backfill/xtcav23_pilot.json \
  --out processed/$TAG.h5 > logs/surrogate/preprocess_$TAG.log 2>&1 || { echo "preprocess failed"; exit 1; }
echo "[$(date +%H:%M)] merged table: $(tail -n 2 logs/surrogate/preprocess_$TAG.log | head -n 1)"
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 $PY scripts/build_truth_table_2026-10-21.py --table processed/$TAG.h5 --workers 56 \
  || { echo "truth failed"; exit 1; }
echo "[$(date +%H:%M)] truth done"
mkdir -p ${RUN}_widened
PYTHONPATH=$XG/src $PY $XG/scripts/stageD2_widen_cnf.py --ckpt $C_B3W --norm processed/${TAG}_norm.json \
  --out ${RUN}_widened/widened.ckpt || { echo "widen failed"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU $PY -m twobunch_cnf.train --config $CNF/configs/c_b3_ema.yaml \
  --processed processed/$TAG.h5 --truth-h5 processed/${TAG}_truth.h5 \
  --role-map processed/role_map_ftc_s0_2026-10-16.json --init-ckpt ${RUN}_widened/widened.ckpt \
  --out $RUN > logs/surrogate/train_C_B3w2_2026-11-03.log 2>&1 || { echo "train failed"; exit 1; }
echo "[$(date +%H:%M)] fine-tune done"
$PY -c "
import json, yaml
k = yaml.safe_load(open('$CNF/src/twobunch_cnf/resources/c_b3_ema/bundle.yaml'))['knobs']
json.dump({d['name']: d['baseline'] for d in k}, open('${RUN}_widened/baseline.json', 'w'), indent=1)"
PYTHONPATH=$WT/src $PY $CNF/scripts/export_bundle.py --ckpt $RUN/checkpoints/final_ema.ckpt \
  --segment-spec configs/segment/segment_baseline.json --baseline-json ${RUN}_widened/baseline.json \
  --name c_b3w2_ema --description "Stage E fit-only: c_b3w_ema fine-tuned on + widebox2_2026-11-02 (E331 box)" \
  --out $XG/models/c_b3w2_ema || { echo "export failed"; exit 1; }
echo "[$(date +%H:%M)] bundle -> $XG/models/c_b3w2_ema"
