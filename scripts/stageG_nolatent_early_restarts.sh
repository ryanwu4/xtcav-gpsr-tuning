#!/bin/bash
# The random restarts of scripts/stageG_nolatent_fits.sh taken early on GPU 1. That queue leaves GPU 1 idle until the
# joint fit has ended (its workers wait for results/stageG/logs/nolatent_queue/joint_done); this chain uses the idle
# time. Nothing queued is delayed by it: the E331 prior-state fit and the joint fit stay on GPU 0 as queued
# (Ryan 11-25: "the joint fit should actually go early. maybe do the additional restarts last"; "you can use both").
# Takes the six restarts in the queue's order (E300 r1..r3, E331 r1..r3) with the queue's own claim marks, so no fit
# runs twice, and stops taking fits once joint_done exists (the queue's two workers go on from there). A day's
# restarts start only after the queue's code-path check of that day has passed. The queue's tracker runs the Bmad
# probes of these fits.
# GPU 1: a fit starts only when GPU 1 has room and no other user's process has been seen on it for 30 min (looked at
# every minute while this chain runs; the first argument is the time of the last sighting before the launch, in epoch
# seconds, default the launch time).
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-early bash scripts/stageG_nolatent_early_restarts.sh \
#     > results/stageG/logs/nolatent_early.log 2>&1 < /dev/null &
set -u
GPU=1
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
SEEN=$Q/gpu1_other_seen
echo ${1:-$(date +%s)} > $SEEN
( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
trap "kill $WATCH 2> /dev/null" EXIT
clear1() { [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; }
for S in E300 E331; do
  [ $S = E300 ] && C="--sessions E300 --variant A $ALL $SE300" || C="--sessions E331 --variant A $ALL $SE331"
  for K in 1 2 3; do
    T=${S}_H_long_nolatent_norowcorr_r$K
    while :; do
      [ -f $Q/joint_done ] && { log "the joint fit has ended; the queue's workers take the remaining fits"; log "chain ended"; exit 0; }
      done_fit $T && continue 2
      [ -d $Q/$T.claim ] && continue 2
      grep -q "$S code-path check passed" $L/nolatent_fits.log && clear1 && break
      sleep 60
    done
    mkdir $Q/$T.claim 2> /dev/null || continue
    log "$T on GPU 1"
    fit $T --seed0 $K || log "$T: no result"
  done
done
log "chain ended"
