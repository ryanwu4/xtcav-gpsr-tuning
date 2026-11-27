#!/bin/bash
# Ryan 11-26 evening: principal-directions fits of the single-day reference fits, and the joint fit repeated with 240
# iterations from several starts ("repeat the joint fit (maybe even run multiple seeds of this ...)", "5% to start";
# docs/stageG_log.md 11-26). Long no-latent surrogate, every fit option as scripts/stageG_nolatent_fits.sh and
# scripts/stageG_nolatent_joint.sh. One GPU per instance; the jobs run one after the other, each fit followed by its
# Bmad probe(s) in the background (the queue's routine: one tracking at a time, scored on GPU 0).
#
# Arguments: GPU JOB...
#   dir:<FIT>     principal-directions fit of the single-day fit <FIT> (the recipe of the E331 reduced fits of 11-19):
#                 sensitivity of the images to the inputs at <FIT>'s fitted state, phases and gains marginalized
#                 (scripts/stageG_e331_jacobian.py; directions above 5 % of the largest singular value); start = <FIT>
#                 projected onto those directions (scripts/stageG_efb_projected_start.py); one schedule of 240
#                 iterations with the input pulls held inside them (--subspace FILE 30) -> <FIT>_dir05
#   joint:0       the joint fit with 12 common inputs, one schedule of 240 iterations, from the start of the first
#                 joint fit (common inputs at their centres, the rest from each day's one-schedule prior-state fit)
#                 -> E300+E331_H_long_nolatent_norowcorr_common12_iters240
#   joint:<K>     the same from random start K (K >= 1; every input drawn about 0.3 widths from its centre), after a
#                 three-iteration check of that start and of the common inputs -> ..._common12_r<K>_iters240
#                 Each day's half of a joint fit is extracted as a single-day fit file for its probe.
# When it may start:
#   GPU 1   after the E331 restarts' second schedules have ended (scope stageG-nolatent-continue-e331) and by the
#           30-minute rule for other users' processes (as scripts/stageG_nolatent_continue.sh)
#   GPU 0   after the restricted fits have ended (the last one of scripts/stageG_nolatent_restricted.sh has a result
#           or was given up, or its scope has ended), then whenever GPU 0 has room for a fit
# Never two instances for the same GPU, and no other chain of mine waiting for that GPU.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-dj1 bash scripts/stageG_nolatent_directions_joint.sh 1 \
#     dir:E300_H_long_nolatent_norowcorr_prior_cont joint:0 joint:1 >> results/stageG/logs/nolatent_dj1.log 2>&1 < /dev/null &
set -u
GPU=$1; shift
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
F=results/stageE/fits
OWN="drive_fraction SOL10111:solenoid_field_scale"
SEXT="S1ELkG S2ELkG S3ELkG S1ER_dkG S2ER_dkG S3ER_dkG"
QW="--sigma E331 Q19851kG 0.64 --sigma E331 Q19871kG 0.42"
VJ="--variant A --session-knobs $OWN $SEXT $MOVERS $QW"
J=E300+E331_H_long_nolatent_norowcorr_common12
LAST_RESTRICTED=E331_H_long_nolatent_norowcorr_robustonly_iters240

if [ $GPU = 1 ]; then
  SEEN=$Q/gpu1_other_seen
  [ -f $SEEN ] || date +%s > $SEEN
  ( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
  trap "kill $WATCH 2> /dev/null" EXIT
  until ! systemctl --user is-active --quiet stageG-nolatent-continue-e331.scope; do sleep 60; done
  room() { [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; }
else
  until done_fit $LAST_RESTRICTED || grep -qE "$LAST_RESTRICTED(: no result| stopped without a result)" $L/nolatent_restricted.log \
    || ! systemctl --user is-active --quiet stageG-nolatent-restricted.scope; do sleep 60; done
  room() { gpu_ok 0; }
fi
log "GPU $GPU is this chain's from here"

half() {       # half SESSION JOINT_TAG PROBE_NAME: the session's half of a joint fit and its Bmad probe
  local SES=$1 TAG=$2 NAME=$3
  [ -f $F/${SES}_from_$TAG.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_extract_session.py $F/$TAG.json --session $SES > $L/extract_${SES}_$TAG.log 2>&1 \
    || { log "$SES half of $TAG not extracted (see $L/extract_${SES}_$TAG.log)"; return 1; }
  nprobe $NAME ${SES}_from_$TAG
}
dirfit() {     # dirfit FIT
  local FIT=$1 S=${1%%_*} RED=${1}_dir05 START=$F/${1}_dir05_start.json
  [ $S = E300 ] && C="--sessions E300 --variant A $ALL $SE300" || C="--sessions E331 --variant A $ALL $SE331"
  done_fit $FIT || { log "$FIT has no result; no directions fit"; return 1; }
  until done_fit $RED || room; do sleep 60; done
  sens $FIT fitted ${FIT}_fitted && start $FIT ${FIT}_fitted $START \
    && fit $RED --iters 240 --init-state $START --subspace $ID/subspace_${FIT}_fitted_cut0.05.json 30 || return 1
  nprobe s2e_efb_probe_${S}_nolatent_norowcorr_${FIT#*_norowcorr_}_dir05 $RED &
}
jointfit() {   # jointfit SEED
  local K=$1 TAG SM
  C="--sessions E300 E331 $ALL $SE300 $SE331"
  [ $K = 0 ] && TAG=${J}_iters240 || TAG=${J}_r${K}_iters240
  until done_fit $TAG || room; do sleep 60; done
  if [ $K = 0 ]; then
    [ -f $F/E300_H_long_nolatent_norowcorr_prior_start_common12.json ] && [ -f $F/E331_H_long_nolatent_norowcorr_prior_start_common12.json ] \
      || { log "$TAG: the first joint fit's start states are missing"; return 1; }
    fit $TAG $VJ --iters 240 --init-state $F/E300_H_long_nolatent_norowcorr_prior_start_common12.json $F/E331_H_long_nolatent_norowcorr_prior_start_common12.json || return 1
  else
    SM=smoke_${J}_r$K
    if ! done_fit $TAG && [ ! -f $L/joint_check_$SM.passed ]; then
      $PY scripts/run_stageE_fit.py $C $VJ --iters 3 --seed0 $K --tag $SM > $L/fit_$SM.log 2>&1 || { log "$TAG: check of the random start stopped (see $L/fit_$SM.log)"; return 1; }
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY scripts/stageG_joint_check_inputs.py $F/$SM.json --expect-common 12 > $L/joint_check_$SM.log 2>&1 \
        || { log "$TAG: the common inputs are not the same in both days' models (see $L/joint_check_$SM.log)"; return 1; }
      touch $L/joint_check_$SM.passed
      log "random start $K checked: $(grep "restart $K: img" $L/fit_$SM.log | cut -c1-110); $(grep "^check passed" $L/joint_check_$SM.log | cut -c1-90)"
    fi
    fit $TAG $VJ --iters 240 --seed0 $K || return 1
  fi
  log "$TAG: $(grep -E "restart $K: img" $L/fit_$TAG.log | cut -c1-140)"
  { half E300 $TAG s2e_efb_probe_E300_nolatent_joint_common12_${TAG#${J}_}; half E331 $TAG s2e_efb_probe_E331_nolatent_joint_common12_${TAG#${J}_}; } &
}

for JOB in "$@"; do
  case $JOB in
    dir:*) dirfit ${JOB#dir:} || log "$JOB: not completed" ;;
    joint:*) jointfit ${JOB#joint:} || log "$JOB: not completed" ;;
    *) log "unknown job $JOB" ;;
  esac
done
log "fits ended; waiting for the probes"
PROBES=$(jobs -p | grep -v "^${WATCH:-none}$")
[ -n "$PROBES" ] && wait $PROBES
log "chain ended"
