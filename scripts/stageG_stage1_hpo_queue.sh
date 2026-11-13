#!/bin/bash
# RETIRED 11-12 23:45: stopped before it launched anything; replaced by stageG_stage1_hpo_queue2.sh.
# Recipe tests on the stage-1 rows, rounds 2 and 3 (Ryan 11-12: queue the next candidates, let the results of the
# earlier trainings choose their settings). Round 1 = full_tw (centroid / covariance weights x4), full_lr3e4,
# full_lr1e3 against the baseline "full"; ranking by scripts/stageG_stage1_hpo_pick.py (registry
# results/stageG/stage1/hpo_registry.json).
#   round 2, once round 1 is scored: the best learning rate of round 1 (with the x4 weights if they beat the
#     baseline) carried into (a) r2_p512: 512 particles per row and twice the epochs (the same compute),
#     (b) r2_warm: the next higher learning rate with a 25-epoch warm-up
#   round 3, once round 2 is scored: the best recipe overall for four times its epochs (74,000 steps at 1,024
#     particles), with snapshots, = the step scaling in physical numbers at a tuned recipe
# All runs: the 2,314 stage-1 training rows, from scratch, snapshots scored by stageG_stage1_score_snaps.sh.
#   scripts/stageG_stage1_hpo_queue.sh   (log results/stageG/logs/stage1_hpo_queue.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=$TB/processed/energyfb_stage1_mfff_P4096_2026-11-11
S=$XG/results/stageG/stage1/surrogate
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
register() { $PY - "$1" "$2" "$3" "$4" "$5" <<'PYEOF'
import json, sys
from pathlib import Path
p = Path("results/stageG/stage1/hpo_registry.json"); r = json.loads(p.read_text())
r[sys.argv[1]] = {"extra": sys.argv[2], "lr": sys.argv[3], "epochs": int(sys.argv[4]), "note": sys.argv[5]}
p.write_text(json.dumps(r, indent=1))
PYEOF
}
launch() {   # tag epochs val gpu extra
  cp ${T}_roles.json ${T}_roles_$1.json
  EXTRA="$5" nohup setsid bash scripts/stageG_stage1_train_one.sh $1 $2 $3 $4 > results/stageG/logs/stage1_train_$1.log 2>&1 < /dev/null &
}
wait_scored() { for t in "$@"; do until [ -f $S/$t.json ] && [ -f $S/${t}_images.json ]; do sleep 180; done; done; }
next_lr() { case $1 in 1e-4) echo 3e-4;; 3e-4) echo 1e-3;; *) echo 3e-3;; esac; }

wait_scored full_tw full_lr3e4 full_lr1e3
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-260
eval "$($PY scripts/stageG_stage1_hpo_pick.py --tags full full_lr3e4 full_lr1e3 --shell)"; LR=$BEST_LR
eval "$($PY scripts/stageG_stage1_hpo_pick.py --shell | grep TW_HELPS)"
W=""; [ $TW_HELPS = 1 ] && W=" --w-mean 4 --w-cov 2"
log "round 1: best learning rate $LR; x4 weights help: $TW_HELPS"
A="--lr $LR$W --resample-p 512 --save-every-n-epochs 100"; B="--lr $(next_lr $LR)$W --warmup-epochs 25 --save-every-n-epochs 50"
register r2_p512 "--lr $LR$W --resample-p 512" $LR 1000 "512 particles per row, twice the epochs"
register r2_warm "--lr $(next_lr $LR)$W --warmup-epochs 25" $(next_lr $LR) 500 "next higher learning rate with a 25-epoch warm-up"
launch r2_p512 1000 2 1 "$A"; launch r2_warm 500 1 0 "$B"
log "round 2 started: r2_p512 ($A) on GPU 1, r2_warm ($B) on GPU 0"
nohup setsid bash scripts/stageG_stage1_score_snaps.sh 1 r2_p512 r2_warm > results/stageG/logs/stage1_score_snaps_r2.log 2>&1 < /dev/null &
wait_scored r2_p512 r2_warm
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-260
eval "$($PY scripts/stageG_stage1_hpo_pick.py --shell)"
E=$((4 * BEST_EPOCHS)); V=4; [ $E -gt 2000 ] && V=8
register r3_long "$BEST_EXTRA" $BEST_LR $E "the best recipe ($BEST_TAG, score $BEST_SCORE) for four times the epochs"
launch r3_long $E $V 1 "$BEST_EXTRA --save-every-n-epochs $((E / 20))"
log "round 3 started: r3_long = $BEST_TAG's recipe ($BEST_EXTRA), $E epochs, on GPU 1"
nohup setsid bash scripts/stageG_stage1_score_snaps.sh 1 r3_long > results/stageG/logs/stage1_score_snaps_r3.log 2>&1 < /dev/null &
wait_scored r3_long
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-260
log "recipe queue done"
