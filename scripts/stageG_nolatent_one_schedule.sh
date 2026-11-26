#!/bin/bash
# One random restart of scripts/stageG_nolatent_fits.sh repeated with a single, longer schedule (default 240
# iterations; the step size is annealed once over the whole fit), to compare with the same restart fitted in two
# schedules of 120 iterations (the restart and its continuation, scripts/stageG_nolatent_continue.sh). The random
# start depends on the seed only, so it is the same start as the restart's.
# Ryan 11-26: "It feels like a single longer schedule would do the same thing and be cleaner"; "lets do your proposed
# test with just one seed" (docs/stageG_log.md 11-26 09:37 and 09:43).
# Arguments: SESSION SEED [ITERS]   ->   results/stageE/fits/<SESSION>_H_long_nolatent_norowcorr_r<SEED>_iters<ITERS>.json
# No Bmad probe.
# GPU 0 by default, where one fit of mine runs at a time: it waits until GPU 0 has room for a fit.
# With ONE_GPU=1 in the environment: GPU 1, after all of the queue's fits are done
# (results/stageG/logs/nolatent_queue/workers_done) and by the 30-minute rule for other users' processes of
# scripts/stageG_nolatent_continue.sh.
# No other chain of mine may be waiting for the same GPU. To run it on GPU 1 before the continuation fits, both in
# one scope, one after the other:
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-gpu1-tail bash -c 'ONE_GPU=1 bash scripts/stageG_nolatent_one_schedule.sh E300 1 \
#     >> results/stageG/logs/nolatent_one_schedule.log 2>&1; bash scripts/stageG_nolatent_continue.sh E300_H_long_nolatent_norowcorr_r2 \
#     E300_H_long_nolatent_norowcorr_r3 E331_H_long_nolatent_norowcorr_prior >> results/stageG/logs/nolatent_continue_gpu1.log 2>&1' \
#     > /dev/null 2>&1 < /dev/null &
set -u
GPU=${ONE_GPU:-0}
S=$1 K=$2 N=${3:-240}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
[ $S = E300 ] && C="--sessions E300 --variant A $ALL $SE300" || C="--sessions E331 --variant A $ALL $SE331"
T=${S}_H_long_nolatent_norowcorr_r${K}_iters$N
if [ $GPU = 1 ]; then
  SEEN=$Q/gpu1_other_seen
  [ -f $SEEN ] || date +%s > $SEEN
  ( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
  trap "kill $WATCH 2> /dev/null" EXIT
  room() { [ -f $Q/workers_done ] && [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; }
else
  room() { gpu_ok 0; }
fi
until done_fit $T || room; do sleep 60; done
fit $T --seed0 $K --iters $N || log "$T: no result"
log "chain ended"
