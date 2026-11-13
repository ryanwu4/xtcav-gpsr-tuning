#!/bin/bash
# Recipe tests on the stage-1 rows, rounds 2 and 3 (Ryan 11-12: queue further tests, let the results choose their
# settings). Replaces stageG_stage1_hpo_queue.sh (stopped 11-12 23:45 before it launched anything) with what round 1
# showed so far: lr 1e-3 is far ahead on validation, and the x4 centroid / covariance weights cut the image error
# (1.41 -> 0.99) while hurting the drive x size, so the weights get their own run instead of being folded in.
# Ranking: scripts/stageG_stage1_hpo_pick.py (registry results/stageG/stage1/hpo_registry.json).
#   round 2, once full_lr3e4 / full_lr1e3 are scored; L = the best learning rate of full / full_lr3e4 / full_lr1e3:
#     r2_tw    L + the x4 weights                                   (GPU 0)
#     r2_warm  the next higher learning rate + 25-epoch warm-up     (GPU 0)
#     r2_p512  L + 512 particles per row, twice the epochs          (GPU 1)
#     r2_half  L on half the training injector points, same steps   (GPU 1; row scaling at the tuned rate, not ranked)
#   round 3, once round 2 is scored:
#     r3_long   the best recipe so far for four times its epochs, 20 snapshots  (GPU 0)
#     r3_combo  L's run + every round-2 change that beat it by 3 %, combined    (GPU 1; skipped unless two or more did)
# All runs from scratch on the 2,314 stage-1 training rows (r2_half: 1,150), snapshots scored by
# stageG_stage1_score_snaps.sh.   scripts/stageG_stage1_hpo_queue2.sh   (log results/stageG/logs/stage1_hpo_queue2.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
T=$TB/processed/energyfb_stage1_mfff_P4096_2026-11-11
S=$XG/results/stageG/stage1/surrogate
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
register() {   # tag extra lr epochs note
  $PY scripts/stageG_stage1_hpo_pick.py --register "$1" "$2" "$3" "$4" "$5"
}
launch() {   # tag epochs val gpu extra [roles suffix to copy]
  cp ${T}_roles${6:-}.json ${T}_roles_$1.json
  EXTRA="$5" nohup setsid bash scripts/stageG_stage1_train_one.sh $1 $2 $3 $4 > results/stageG/logs/stage1_train_$1.log 2>&1 < /dev/null &
}
wait_scored() { for t in "$@"; do until [ -f $S/$t.json ] && [ -f $S/${t}_images.json ]; do sleep 180; done; done; }
next_lr() { case $1 in 1e-4) echo 3e-4;; 3e-4) echo 1e-3;; *) echo 3e-3;; esac; }
score_of() { $PY scripts/stageG_stage1_hpo_pick.py --score-of $1; }
beats() { $PY scripts/stageG_stage1_hpo_pick.py --beats $1 $2; }   # 1 if tag $1 scores 3 % below tag $2

wait_scored full_lr3e4 full_lr1e3
$PY scripts/stageG_stage1_hpo_pick.py | cut -c1-300
eval "$($PY scripts/stageG_stage1_hpo_pick.py --tags full full_lr3e4 full_lr1e3 --shell)"
L=$BEST_LR; LTAG=$BEST_TAG; H=$(next_lr $L); W="--w-mean 4 --w-cov 2"
log "round 1: best learning rate $L ($LTAG)"
register r2_tw "--lr $L $W" $L 500 "the x4 centroid / covariance weights at the best learning rate"
register r2_warm "--lr $H --warmup-epochs 25" $H 500 "the next higher learning rate with a 25-epoch warm-up"
register r2_p512 "--lr $L --resample-p 512" $L 1000 "512 particles per row, twice the epochs"
launch r2_tw 500 1 0 "--lr $L $W --save-every-n-epochs 50"
launch r2_warm 500 1 0 "--lr $H --warmup-epochs 25 --save-every-n-epochs 50"
launch r2_p512 1000 2 1 "--lr $L --resample-p 512 --save-every-n-epochs 100"
launch r2_half 1028 2 1 "--lr $L --save-every-n-epochs 103" _half
log "round 2 started: r2_tw, r2_warm (lr $H) on GPU 0; r2_p512, r2_half on GPU 1"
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
