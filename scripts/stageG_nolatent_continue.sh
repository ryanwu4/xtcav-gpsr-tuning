#!/bin/bash
# Fits of scripts/stageG_nolatent_fits.sh fitted on from their own end state for a second fit's time (tag <fit>_cont),
# to tell a start that had not converged in its 120 iterations from one that ends in a different minimum (the first
# E300 random restart ended at image loss 0.508 against 0.458 from the prior state; docs/stageG_log.md 11-26 00:30).
# Arguments: the fits to continue, in order, e.g.
#   E300_H_long_nolatent_norowcorr_prior E300_H_long_nolatent_norowcorr_r1
# A fit that has no result when its turn comes is skipped. No Bmad probes.
# GPU 1 only, in the time the other chains leave it idle: after the early restarts' chain (scope
# stageG-nolatent-early) has ended, and either before the joint fit has ended (the queue's workers still wait) or
# after all of the queue's fits are done (results/stageG/logs/nolatent_queue/workers_done). The 30-minute rule for
# other users' processes on GPU 1 as in scripts/stageG_nolatent_early_restarts.sh. Start it only when no other chain
# of mine is waiting for GPU 1 (two could start together; a fit takes 45 of 82 GB).
# With CONT_GPU=0 in the environment: on GPU 0 instead, whenever it has room, and only while the joint fit has not
# ended (joint_done absent: until then the queue leaves GPU 0 idle once the prior-state fits are done). Give it only
# as many fits as end well before the joint fit can (a fit of E300 takes about 55 min on GPU 0).
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-continue bash scripts/stageG_nolatent_continue.sh \
#     E300_H_long_nolatent_norowcorr_prior E300_H_long_nolatent_norowcorr_r1 > results/stageG/logs/nolatent_continue.log 2>&1 < /dev/null &
set -u
GPU=${CONT_GPU:-1}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
if [ $GPU = 0 ]; then
  idle1() { [ -f $Q/joint_done ] || gpu_ok 0; }
else
  SEEN=$Q/gpu1_other_seen
  [ -f $SEEN ] || date +%s > $SEEN
  ( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
  trap "kill $WATCH 2> /dev/null" EXIT
  early_runs() { systemctl --user is-active --quiet stageG-nolatent-early.scope; }
  clear1() { [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; }
  idle1() { ! early_runs && { [ ! -f $Q/joint_done ] || [ -f $Q/workers_done ]; } && clear1; }
fi
for T in "$@"; do
  [ ${T%%_*} = E300 ] && C="--sessions E300 --variant A $ALL $SE300" || C="--sessions E331 --variant A $ALL $SE331"
  until done_fit ${T}_cont || idle1; do sleep 60; done
  [ $GPU = 0 ] && [ -f $Q/joint_done ] && { log "the joint fit has ended; GPU 0 is the queue's again"; break; }
  done_fit $T || { log "$T has no result; not continued"; continue; }
  fit ${T}_cont --init-state results/stageE/fits/$T.json || log "${T}_cont: no result"
done
log "chain ended"
