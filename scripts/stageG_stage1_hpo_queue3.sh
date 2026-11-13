#!/bin/bash
# Recipe tests, restart after the 11-13 07:13 stop: resumes the four round-2 runs of stageG_stage1_hpo_queue2.sh
# from their last checkpoints (train --resume: weights, optimizer, schedule, epoch; the weight average restarts),
# scores them, then round 3 exactly as queue2 (the best recipe for four times its epochs; the combination of the
# round-2 changes that beat lr 1e-3's run by 3 %, if two or more did). Round 1 result: L = 1e-3 (full_lr1e3).
#   scripts/stageG_stage1_hpo_queue3.sh   (log results/stageG/logs/stage1_hpo_queue3.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=$TB/processed/energyfb_stage1_mfff_P4096_2026-11-11
S=$XG/results/stageG/stage1/surrogate
L=1e-3; LTAG=full_lr1e3; H=3e-3; W="--w-mean 4 --w-cov 2"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
register() { $PY scripts/stageG_stage1_hpo_pick.py --register "$1" "$2" "$3" "$4" "$5"; }
launch() {   # tag epochs val gpu extra [roles suffix to copy]
  [ -f ${T}_roles_$1.json ] || cp ${T}_roles${6:-}.json ${T}_roles_$1.json
  EXTRA="$5" nohup setsid bash scripts/stageG_stage1_train_one.sh $1 $2 $3 $4 > results/stageG/logs/stage1_train_$1.log 2>&1 < /dev/null &
}
resume() {   # tag epochs val gpu extra
  launch $1 $2 $3 $4 "$5 --resume trained/energyfb_stage1_mfff_$1_2026-11-11/checkpoints/last.ckpt"
}
wait_scored() { for t in "$@"; do until [ -f $S/$t.json ] && [ -f $S/${t}_images.json ]; do sleep 180; done; done; }
beats() { $PY scripts/stageG_stage1_hpo_pick.py --beats $1 $2; }

resume r2_tw 500 1 0 "--lr $L $W --save-every-n-epochs 50"
resume r2_warm 500 1 0 "--lr $H --warmup-epochs 25 --save-every-n-epochs 50"
resume r2_p512 1000 2 1 "--lr $L --resample-p 512 --save-every-n-epochs 100"
resume r2_half 1028 2 1 "--lr $L --save-every-n-epochs 103"
log "round 2 resumed from the last checkpoints: r2_tw, r2_warm on GPU 0; r2_p512, r2_half on GPU 1"
nohup setsid bash scripts/stageG_stage1_score_snaps.sh 0 r2_tw r2_warm > results/stageG/logs/stage1_score_snaps_r2a.log 2>&1 < /dev/null &
nohup setsid bash scripts/stageG_stage1_score_snaps.sh 1 r2_p512 r2_half > results/stageG/logs/stage1_score_snaps_r2b.log 2>&1 < /dev/null &
wait_scored r2_tw r2_warm r2_p512 r2_half
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-300
C="--lr $L"; NC=0; CE=500; CV=1
[ "$(beats r2_warm $LTAG)" = 1 ] && { C="--lr $H --warmup-epochs 25"; NC=$((NC + 1)); }
[ "$(beats r2_tw $LTAG)" = 1 ] && { C="$C $W"; NC=$((NC + 1)); }
[ "$(beats r2_p512 $LTAG)" = 1 ] && { C="$C --resample-p 512"; NC=$((NC + 1)); CE=1000; CV=2; }
eval "$($PY scripts/stageG_stage1_hpo_pick.py --tags full full_tw full_lr3e4 full_lr1e3 r2_tw r2_warm r2_p512 --shell)"
E=$((4 * BEST_EPOCHS)); V=4; [ $E -gt 2000 ] && V=8
register r3_long "$BEST_EXTRA" $BEST_LR $E "the best recipe so far ($BEST_TAG, score $BEST_SCORE) for four times the epochs"
launch r3_long $E $V 0 "$BEST_EXTRA --save-every-n-epochs $((E / 20))"
log "round 3: r3_long = $BEST_TAG's recipe ($BEST_EXTRA), $E epochs, GPU 0"
nohup setsid bash scripts/stageG_stage1_score_snaps.sh 0 r3_long > results/stageG/logs/stage1_score_snaps_r3a.log 2>&1 < /dev/null &
if [ $NC -ge 2 ]; then
  register r3_combo "$C" "$(echo $C | awk '{print $2}')" $CE "the $NC round-2 changes that beat $LTAG, combined"
  launch r3_combo $CE $CV 1 "$C --save-every-n-epochs $((CE / 10))"
  log "round 3: r3_combo ($C), $CE epochs, GPU 1"
  nohup setsid bash scripts/stageG_stage1_score_snaps.sh 1 r3_combo > results/stageG/logs/stage1_score_snaps_r3b.log 2>&1 < /dev/null &
  wait_scored r3_combo
else
  log "round 3: no combination run ($NC round-2 changes beat $LTAG by 3 %)"
fi
wait_scored r3_long
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-300
log "recipe queue done"
