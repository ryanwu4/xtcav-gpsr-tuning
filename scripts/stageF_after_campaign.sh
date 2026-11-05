#!/bin/bash
# Stage F, after the campaign (twobunch-s2e-rl data/stageF_2026-11-04 -> .worktrees/stageF_campaign/data): the
# pooled 39-knob table (C_B3's six campaigns + widebox + widebox2 + stageF; frame xtcav24f_l0bf_inj13f united with
# the three older boxes, old sigma_t_ps -> both pulse lengths, Q6EkG held at -142.271 there; branch stageF-retrain)
# and its full-particle truth, then two trainings side by side (Ryan 11-04):
#   GPU 0  from scratch, C_B3 recipe (latent, SW, pair loss, EMA), 300 epochs, lr 1e-4 cosine  -> models/c_f_ema
#   GPU 1  warm-start control: c_b3w2_ema widened exactly to the 39-knob frame (stageF_widen_cnf.py), C_B3's
#          fine-tune recipe (20 epochs, lr 2e-5)                                                -> models/c_b3w2f_ema
# Both: the ftc_s0 role map (old rows keep c_b3w2's train/val roles), the Stage F test injectors held out.
set -u
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
CNF=/home/rwu4/photoinjector-rl/facet2-twobunch-cnf
RT=$TB/.worktrees/stageF_retrain              # pooling code (branch stageF-retrain); data -> ../../data
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
DATE=${DATE:-2026-11-05}
TAG=xtcav24f_pool_P4096_$DATE
RUN_S=trained/xtcav24f_scratch_$DATE
RUN_W=trained/xtcav24f_C_B3w2f_$DATE
C_B3W2=$TB/trained/xtcav23ew2_C_B3w2_2026-11-03/checkpoints/final_ema.ckpt
ROLE=processed/role_map_ftc_s0_2026-10-16.json
SUBDIRS=xtcav23_full,xtcav23_pilot,injector_full,injector_topup,injector_cov_2026-10-16,compress_sweeps_2026-10-21,widebox_2026-10-30,widebox2_2026-11-02,stageF_2026-11-04
POOL=xtcav24f_l0bf_inj13f+xtcav23e_l0b2_inj12+xtcav23w_l0b2_inj12w+xtcav23w2_l0b2_inj12w2
cd $TB
until grep -q "^Done:" logs/stageF_2026-11-04/run.log 2>/dev/null; do sleep 120; done
echo "[$(date +%H:%M)] campaign: $(grep "^Done:" logs/stageF_2026-11-04/run.log)"
mkdir -p logs/surrogate
if [ ! -f processed/$TAG.h5 ]; then
  PYTHONPATH=$RT/src OMP_NUM_THREADS=1 $PY -m twobunch_s2e_rl.surrogate.preprocess \
    --subdir $SUBDIRS --sweep-set $POOL --treaty-point XTCAVF --transmission per_sample --P 4096 \
    --allow-fixed-mismatch num_macro_particles \
    --campaign-json xtcav23_full=results/1_datagen/injector_pilot_2026-10-14/campaign_backfill/xtcav23_full.json \
    --campaign-json xtcav23_pilot=results/1_datagen/injector_pilot_2026-10-14/campaign_backfill/xtcav23_pilot.json \
    --out processed/$TAG.h5 > logs/surrogate/preprocess_$TAG.log 2>&1 || { echo "preprocess failed"; exit 1; }
fi
echo "[$(date +%H:%M)] pooled table: $(grep "^Wrote" logs/surrogate/preprocess_$TAG.log)"
$PY $XG/scripts/stageF_pool_check.py --table processed/$TAG.h5 \
  --ref processed/xtcav23ew2_inj_cov_sw_wb_wb2_P4096_2026-11-03.h5 || { echo "pool check failed"; exit 1; }
[ -f processed/${TAG}_truth.h5 ] || PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 $PY scripts/build_truth_table_2026-10-21.py \
  --table processed/$TAG.h5 --workers 100 || { echo "truth failed"; exit 1; }
echo "[$(date +%H:%M)] truth done"
mkdir -p ${RUN_W}_widened
$PY $XG/scripts/stageF_widen_cnf.py --ckpt $C_B3W2 --norm processed/${TAG}_norm.json \
  --out ${RUN_W}_widened/widened.ckpt || { echo "widen failed"; exit 1; }
COMMON=(--config $CNF/configs/c_b3_ema.yaml --processed processed/$TAG.h5 --truth-h5 processed/${TAG}_truth.h5
        --role-map $ROLE)
CUDA_VISIBLE_DEVICES=0 $PY -m twobunch_cnf.train "${COMMON[@]}" --epochs 300 --lr 1e-4 \
  --out $RUN_S > logs/surrogate/train_xtcav24f_scratch_$DATE.log 2>&1 &
PID_S=$!
CUDA_VISIBLE_DEVICES=1 $PY -m twobunch_cnf.train "${COMMON[@]}" --init-ckpt ${RUN_W}_widened/widened.ckpt \
  --out $RUN_W > logs/surrogate/train_xtcav24f_C_B3w2f_$DATE.log 2>&1 &
PID_W=$!
echo "[$(date +%H:%M)] training: scratch pid $PID_S (GPU 0), warm control pid $PID_W (GPU 1)"
export_one() {  # run dir, bundle name, description
  PYTHONPATH=$RT/src $PY $CNF/scripts/export_bundle.py --ckpt $1/checkpoints/final_ema.ckpt \
    --segment-spec configs/segment/segment_baseline.json --knob-meta $XG/configs/knob_meta_stageF.yaml \
    --name $2 --description "$3" --out $XG/models/$2 || { echo "export $2 failed"; return 1; }
  echo "[$(date +%H:%M)] bundle -> $XG/models/$2"
}
wait $PID_W && echo "[$(date +%H:%M)] warm control done: $(grep "^Best checkpoint" logs/surrogate/train_xtcav24f_C_B3w2f_$DATE.log)" \
  && export_one $RUN_W c_b3w2f_ema "Stage F fit-only control: c_b3w2_ema widened to the 39-knob frame, fine-tuned on the pooled Stage F table" \
  || echo "[$(date +%H:%M)] warm control FAILED (see logs/surrogate/train_xtcav24f_C_B3w2f_$DATE.log)"
wait $PID_S && echo "[$(date +%H:%M)] scratch done: $(grep "^Best checkpoint" logs/surrogate/train_xtcav24f_scratch_$DATE.log)" \
  && export_one $RUN_S c_f_ema "Stage F fit-only: trained from scratch on the pooled Stage F table (39 knobs, split pulse lengths, Q6E)" \
  || echo "[$(date +%H:%M)] scratch FAILED (see logs/surrogate/train_xtcav24f_scratch_$DATE.log)"
