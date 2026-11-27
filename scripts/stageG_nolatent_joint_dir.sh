#!/bin/bash
# Principal-directions fit of the joint E300 + E331 fit (Ryan 11-26: "Can we also do the principal directions fits
# afterwards for E300/E331/joint?", "5% to start"; docs/stageG_log.md 11-26 and 11-27). Long no-latent surrogate, the
# joint fit's options of scripts/stageG_nolatent_directions_joint.sh.
# Arguments: GPU JOINT_FIT...   the candidate joint fits. The chain waits until each has a result or its chain logged
#   that it stopped without one, then takes the one with the lowest image loss as the reference (the rule used for
#   the single-day references) and:
#   1. each day's half of it as a single-day fit file (scripts/stageG_extract_session.py) and each half's sensitivity
#      at its fitted state (scripts/stageG_e331_jacobian.py --state fitted, nuisances marginalized)
#   2. the joint directions (sum of the two days' marginalized information in the joint input coordinates, 5 % cut)
#      and the start state (the reference projected onto them): scripts/stageG_joint_directions.py
#   3. a three-iteration check of the restricted joint fit, then the fit: 240 iterations, one schedule, input pulls
#      held inside the directions (--subspace FILE 30) -> <REFERENCE>_dir05
#   4. each day's half of that fit and its Bmad probe (the queue's routine: one tracking at a time, scored on GPU 0)
# GPU 1: by the 30-minute rule for other users' processes (as scripts/stageG_nolatent_continue.sh); GPU 0: when it has
# room for a fit. No other chain of mine may be waiting for the same GPU.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-joint-dir bash scripts/stageG_nolatent_joint_dir.sh 1 \
#     E300+E331_H_long_nolatent_norowcorr_common12_iters240 E300+E331_H_long_nolatent_norowcorr_common12_r1_iters240 \
#     >> results/stageG/logs/nolatent_joint_dir.log 2>&1 < /dev/null &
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
C="--sessions E300 E331 $ALL $SE300 $SE331"
J=E300+E331_H_long_nolatent_norowcorr_common12

finished() { done_fit $1 || grep -qF "$1 stopped without a result" $L/nolatent_dj0.log $L/nolatent_dj1.log 2> /dev/null; }
log "waiting for the candidate joint fits: $*"
for T in "$@"; do until finished $T; do sleep 60; done; done
REF=$($PY - "$@" <<'EOF'
import json, sys
best = None
for t in sys.argv[1:]:
    try:
        d = json.load(open(f"results/stageE/fits/{t}.json"))
        v = min(q["final_img_loss"] for q in d["fits"])
    except (OSError, KeyError, ValueError):
        continue
    if best is None or v < best[1]:
        best = (t, v)
print(best[0] if best else "")
EOF
)
[ -n "$REF" ] || { log "none of the candidates has a result; stopped"; exit 1; }
log "reference: $REF ($(grep -h "$REF restart" $L/fit_$REF.log | tail -n 1 | cut -c1-120))"

if [ $GPU = 1 ]; then
  SEEN=$Q/gpu1_other_seen
  [ -f $SEEN ] || date +%s > $SEEN
  ( while :; do others_on 1 && date +%s > $SEEN; sleep 60; done ) & WATCH=$!
  trap "kill $WATCH 2> /dev/null" EXIT
  room() { [ "$(gpu_free 1)" -ge $NEED_FIT ] 2> /dev/null && ! others_on 1 && [ $(( $(date +%s) - $(cat $SEEN) )) -ge 1800 ]; }
else
  room() { gpu_ok 0; }
fi
RED=${REF}_dir05
until done_fit $RED || room; do sleep 60; done
log "GPU $GPU is this chain's from here"

for S in E300 E331; do
  [ -f $F/${S}_from_$REF.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_extract_session.py $F/$REF.json --session $S > $L/extract_${S}_$REF.log 2>&1 \
    || { log "$S half of $REF not extracted (see $L/extract_${S}_$REF.log)"; exit 1; }
done
if ! done_fit $RED; then
  sens E300_from_$REF fitted E300_from_${REF}_fitted && sens E331_from_$REF fitted E331_from_${REF}_fitted || { log "chain stopped"; exit 1; }
  SUB=$ID/subspace_${REF}_fitted_cut0.05.json
  S3=$F/${REF}_dir05_start_E300.json S1=$F/${REF}_dir05_start_E331.json
  if [ ! -f $S3 ] || [ ! -f $S1 ] || [ ! -f $SUB ]; then
    $PY scripts/stageG_joint_directions.py $F/$REF.json --e300 E300_from_${REF}_fitted --e331 E331_from_${REF}_fitted \
      > $L/joint_directions_$REF.log 2>&1 || { log "joint directions not made (see $L/joint_directions_$REF.log)"; exit 1; }
  fi
  log "joint directions: $(grep "^cut" $L/joint_directions_$REF.log | cut -c1-150); $(grep "with the pulls projected" $L/joint_directions_$REF.log | cut -c1-90)"
  SM=smoke_$RED
  if [ ! -f $L/check_$SM.passed ]; then
    $PY scripts/run_stageE_fit.py $C $VJ --iters 3 --init-state $S3 $S1 --subspace $SUB 30 --tag $SM > $L/fit_$SM.log 2>&1 \
      || { log "check of the restricted joint fit stopped (see $L/fit_$SM.log)"; exit 1; }
    touch $L/check_$SM.passed
    log "restricted joint fit checked: $(grep "restart 0: img" $L/fit_$SM.log | cut -c1-120)"
  fi
  fit $RED $VJ --iters 240 --init-state $S3 $S1 --subspace $SUB 30 || { log "chain stopped"; exit 1; }
fi
for S in E300 E331; do
  [ -f $F/${S}_from_$RED.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_extract_session.py $F/$RED.json --session $S > $L/extract_${S}_$RED.log 2>&1 \
    || { log "$S half of $RED not extracted (see $L/extract_${S}_$RED.log)"; continue; }
  nprobe s2e_efb_probe_${S}_nolatent_joint_common12_${RED#${J}_} ${S}_from_$RED || log "probe of the $S half of $RED: no score"
done
log "chain ended"
