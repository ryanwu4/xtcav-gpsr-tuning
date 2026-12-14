#!/bin/bash
# 12-14 retrain, plan step 5 (docs/retrain_plan_1211.md; Ryan 12-14 "go ahead"; GPU 1 reserved for Ryan's RL thread, so
# everything here runs on GPU 0, one after the other). After retrain3_batch1 has finished tracking:
#   1. merged table at MFFF in the 39-input frame xtcav29_l0b25_inj13f: stage 1 + stage 2 a / b / c + retrain3 batch 1
#      (twobunch-s2e-rl worktree stageG_retrain3; older rows carry the 2024 Q1E / Q3E defaults through KNOB_ALIASES)
#   2. its truth table; 3. role map (every row of the 35-input training table keeps its role; the new batch split by
#      group, scripts/stageG_stage2_roles.py)
#   4. fine-tune: the incumbent c_h_long_nolatent_ema widened to 39 inputs (trained/retrain3_init/, exact), the
#      incumbent's recipe at lr 3e-4 for ~37k steps (a quarter of its length)
#   5. from scratch: the incumbent's recipe (scripts/stageG_latent_test_long.sh: resample 512, w_mean 4, w_cov 2, lr 1e-3,
#      no beam latent) at the incumbent's step count (~148k steps)
# Both judged later by the acceptance test of the plan. Nothing that exists is changed.
#   nohup setsid bash scripts/stageG_retrain3_chain.sh > results/stageG/logs/retrain3_chain.log 2>&1 < /dev/null &
set -u
GPU=0
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
WR=$TB/.worktrees/stageG_retrain3
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
B=retrain3_batch1_2026-12-14
TABLE=retrain3_all_mfff_P4096_2026-12-14
BASE=energyfb_stage1_2abc_mfff_P4096_2026-11-14
S1=energyfb_stage1_mfff_P4096_2026-11-11
SUB=energyfb_stage1_2026-11-10,energyfb_stage2a_2026-11-12,energyfb_stage2b_2026-11-12,energyfb_stage2c_2026-11-12,$B
INIT=$TB/trained/retrain3_init/c_h_long_nolatent_ema_widened39.ckpt
RECIPE="--resample-p 512 --w-mean 4 --w-cov 2 --beam-latent-dim 0"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

until grep -q "^Done" $TB/data/$B/run.log 2>/dev/null; do sleep 300; done
log "batch 1 finished: $(grep '^Done' $TB/data/$B/run.log | cut -c1-80)"
cd $TB
if [ ! -f processed/$TABLE.h5 ]; then
  PYTHONPATH=$WR/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY -m twobunch_s2e_rl.surrogate.preprocess --data-root $TB/data --subdir $SUB \
    --sweep-set xtcav29_l0b25_inj13f --treaty-point MFFF --transmission per_sample --P 4096 --out processed/$TABLE.h5 \
    > logs/surrogate/preprocess_$TABLE.log 2>&1 || { log "preprocess failed"; exit 1; }
fi
log "table: $(grep -v Warning logs/surrogate/preprocess_$TABLE.log | grep '^Wrote' | cut -c1-160)"
if [ ! -f processed/${TABLE}_truth.h5 ]; then
  PYTHONPATH=$WR/src OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" $PY $WR/scripts/build_truth_table_2026-10-21.py --table processed/$TABLE.h5 \
    --workers 16 --treaty-point MFFF > logs/surrogate/truth_$TABLE.log 2>&1 || { log "truth table failed"; exit 1; }
fi
log "truth table done"
cd $XG
$PY scripts/stageG_stage2_roles.py --table $TABLE --base $BASE --tag r3_ft --seed 20261214 > results/stageG/logs/stage2_roles_r3.log 2>&1 \
  || { log "role map failed"; exit 1; }
cp -n $TB/processed/${S1}_roles_r3_ft.json $TB/processed/${S1}_roles_r3_scratch.json
log "$(tail -1 results/stageG/logs/stage2_roles_r3.log | cut -c1-160)"
SPE=$(grep -o '([0-9]* steps per epoch' results/stageG/logs/stage2_roles_r3.log | grep -o '[0-9]*')
EP_FT=$((37000 / SPE)); EP_SC=$((148000 / SPE))
log "fine-tune: $EP_FT epochs of $SPE steps on GPU $GPU (from $INIT)"
EXTRA="$RECIPE --lr 3e-4 --init-ckpt $INIT --save-every-n-epochs $((EP_FT / 5))" bash scripts/stageG_stage2_train_one.sh $TABLE r3_ft $EP_FT 2 $GPU
log "from scratch: $EP_SC epochs of $SPE steps on GPU $GPU"
EXTRA="$RECIPE --lr 1e-3 --save-every-n-epochs $((EP_SC / 10))" bash scripts/stageG_stage2_train_one.sh $TABLE r3_scratch $EP_SC 2 $GPU
log "retrain3 chain done"
