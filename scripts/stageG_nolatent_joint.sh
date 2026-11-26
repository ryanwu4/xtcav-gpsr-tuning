#!/bin/bash
# Joint E300 + E331 fit with the long no-latent surrogate and some machine inputs common to both days (Ryan 11-25:
# "the joint fit should actually go early"; he agreed to the list of common inputs below and to running the
# separate-states joint fit only if time allows). One full fit, variant A; every fit option as the single-day fits of
# scripts/stageG_nolatent_fits.sh (no row correction, charge model from the pulses, movers 0 +- 1 mm; the options are
# in scripts/stageG_nolatent_lib.sh).
#   common to both days (12): launch quads Q19851 / Q19871, gun phase and field, L0B phase, L0AF phase, laser spot
#                             size, truncation radius, MTE and timing, BC14 and BC20 energy setpoint offsets
#   per day (20):             the six sextupole strengths, the eight sextupole movers, drive fraction and solenoid
#                             (--session-knobs), charge, laser delay and the two pulse lengths (the variant's own);
#                             and everything that is not a machine input (L1 / L2 offsets and per-run shifts, scan
#                             gains, streak, energy scale, FF settings)
# E331 takes E300's widths on the launch quads (the 04-15 readbacks +- 1 %) so that a common value is the same in both
# days' models; scripts/stageG_joint_check_inputs.py checks every common input's centre, width and limits.
# Start: the common inputs at their centres, the rest from each day's prior-state fit with this surrogate
# (scripts/stageG_joint_start.py). This chain waits for those two fits.
#   1. three-iteration code-path check and the check of the common inputs (not a fit)
#   2. full fit E300+E331_H_long_nolatent_norowcorr_common12. When it has ended, with or without a result,
#      results/stageG/logs/nolatent_queue/joint_done is written, which lets the queue go on to the restarts.
#   3. each day's half as a single-day fit file and its Bmad probe
#      (data/s2e_efb_probe_E300_nolatent_joint_common12, data/s2e_efb_probe_E331_nolatent_joint_common12)
# With "separate" as the first argument: instead the joint fit with separate machine states (variant B, only the image
# blur shared; start = the two prior-state fits; E300+E331_H_long_nolatent_norowcorr_separate) and its two probes.
# Rerunning skips finished steps.
# GPU: 0 by default. With JOINT_GPU=1 in the environment the fit runs on GPU 1 (an E331 fit takes 97 min there and
# about three times as long on GPU 0 beside the RL session's runs; docs/stageG_log.md 11-26 02:32): it starts once the
# early restarts' chain (scope stageG-nolatent-early) has ended and GPU 1 is clear by that chain's rule (room for a
# fit, no other user's process seen on it for 30 min), and goes to GPU 0 if GPU 1 has not been clear for an hour.
# No other chain of mine may be waiting for GPU 1 at that time (scripts/stageG_nolatent_continue.sh is started only
# after results/stageG/logs/nolatent_queue/joint_done exists).
#   JOINT_GPU=1 nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-joint-b bash scripts/stageG_nolatent_joint.sh \
#     >> results/stageG/logs/nolatent_joint.log 2>&1 < /dev/null &
set -u
GPU=${JOINT_GPU:-0}
MODE=${1:-common12}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
C="--sessions E300 E331 $ALL $SE300 $SE331"
F=results/stageE/fits
F300=E300_H_long_nolatent_norowcorr_prior
F331=E331_H_long_nolatent_norowcorr_prior
OWN="drive_fraction SOL10111:solenoid_field_scale"
SEXT="S1ELkG S2ELkG S3ELkG S1ER_dkG S2ER_dkG S3ER_dkG"
QW="--sigma E331 Q19851kG 0.64 --sigma E331 Q19871kG 0.42"
half() {       # half SESSION JOINT_TAG PROBE_NAME: the session's half of a joint fit and its Bmad probe
  local SES=$1 TAG=$2 NAME=$3
  [ -f $F/${SES}_from_$TAG.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_extract_session.py $F/$TAG.json --session $SES > $L/extract_${SES}_$TAG.log 2>&1 \
    || { log "$SES half of $TAG not extracted (see $L/extract_${SES}_$TAG.log)"; return 1; }
  nprobe $NAME ${SES}_from_$TAG
}

if [ $GPU = 1 ]; then      # keep the time of the last sighting of another user's process on GPU 1, as the early restarts' chain does
  SEEN=$Q/gpu1_other_seen
  [ -f $SEEN ] || date +%s > $SEEN
  ( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
  trap "kill $WATCH 2> /dev/null" EXIT
fi
log "waiting for the two prior-state fits ($F300, $F331)"
until done_fit $F300 && done_fit $F331; do sleep 60; done
if [ $GPU = 1 ]; then
  until ! systemctl --user is-active --quiet stageG-nolatent-early.scope; do sleep 60; done
  T0=$(date +%s)
  until [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; do
    [ $(( $(date +%s) - T0 )) -ge 3600 ] && { GPU=0; export CUDA_VISIBLE_DEVICES=0; log "GPU 1 has not been clear for an hour"; break; }
    sleep 60
  done
fi
[ $GPU = 0 ] && until gpu_ok 0; do sleep 60; done
log "the joint fit's steps run on GPU $GPU"

if [ $MODE = separate ]; then
  TAG=E300+E331_H_long_nolatent_norowcorr_separate
  fit $TAG --variant B --init-state $F/$F300.json $F/$F331.json || { log "chain stopped"; exit 1; }
  half E300 $TAG s2e_efb_probe_E300_nolatent_joint_separate
  half E331 $TAG s2e_efb_probe_E331_nolatent_joint_separate
  log "chain ended"
  exit 0
fi

TAG=E300+E331_H_long_nolatent_norowcorr_common12
SM=smoke_$TAG
V="--variant A --session-knobs $OWN $SEXT $MOVERS $QW"
giveup() { log "$1; the queue goes on without the joint fit"; touch $Q/joint_done; exit 1; }
if ! done_fit $TAG; then
  if [ ! -f $L/joint_check_$SM.passed ]; then
    $PY scripts/run_stageE_fit.py $C $V --iters 3 --tag $SM > $L/fit_$SM.log 2>&1 || giveup "code-path check stopped (see $L/fit_$SM.log)"
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY scripts/stageG_joint_check_inputs.py $F/$SM.json --expect-common 12 > $L/joint_check_$SM.log 2>&1 \
      || giveup "the common inputs are not the same in both days' models (see $L/joint_check_$SM.log)"
    grep -q '"row_correction": false' $F/$SM.json && grep -q '"charge_model": "pulses"' $F/$SM.json && grep -q "\"model\": \"$MODEL\"" $F/$SM.json \
      || giveup "code-path check: settings not recorded as asked"
    touch $L/joint_check_$SM.passed
    log "code-path check passed: $(grep "restart 0: img" $L/fit_$SM.log | cut -c1-120); $(grep "^check passed" $L/joint_check_$SM.log | cut -c1-100)"
  fi
  [ -f $F/${F300}_start_common12.json ] && [ -f $F/${F331}_start_common12.json ] \
    || $PY scripts/stageG_joint_start.py $F/$F300.json $F/$F331.json --tag common12 > $L/joint_start_common12.log 2>&1 \
    || giveup "start states not written (see $L/joint_start_common12.log)"
  fit $TAG $V --init-state $F/${F300}_start_common12.json $F/${F331}_start_common12.json || giveup "the joint fit has no result"
fi
touch $Q/joint_done
log "joint fit done; the queue goes on to the restarts"
half E300 $TAG s2e_efb_probe_E300_nolatent_joint_common12
half E331 $TAG s2e_efb_probe_E331_nolatent_joint_common12
log "chain ended"
