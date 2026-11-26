#!/bin/bash
# The state fits repeated with the long no-latent surrogate, from several starts (Ryan 11-25 19:36: "lets make a
# notebook entry after this new surrogate comes in tonight and we repeat the procedure with the new surrogate";
# "multiple random restarts to see if perturbations are unique or robust"; "negotiate with the RL agent for gpu
# access, you can use both"; docs/stageG_log.md 11-25 20:17).
# Model: fit model cnf_h_long_nolatent_boxcentre = bundle models/c_h_long_nolatent_ema, which the surrogate session
# writes when the run has passed its bar; this chain waits for it.
# Set-up of every fit: no row correction on any side, charge model from the pulses, sextupole movers 0 +- 1 mm,
# otherwise as scripts/stageG_e300_norowcorr.sh (E300) and scripts/stageG_e331_norowcorr.sh (E331).
# Per day five fits, each followed by its Bmad probe (data/s2e_efb_probe_<day>_nolatent_norowcorr_<start>):
#   _prior        from the prior state
#   _r1 _r2 _r3   random restarts (--seed0 1..3: every input starts about 0.6 prior widths from its centre at random,
#                 the per-run L1 shifts 0.5 deg rms; run_stageE_fit.jitter)
#   _from_old     from the current surrogate's fitted state without the row correction, carried over at the same
#                 physical inputs (scripts/stageG_carry_state.py)
# Order (Ryan 11-25 ~21:00: the joint fit early, the additional restarts last): the two prior-state fits (E300, E331);
# then the joint E300 + E331 fit, which is another chain's (scripts/stageG_nolatent_joint.sh): this chain goes on only
# when results/stageG/logs/nolatent_queue/joint_done exists (written by that chain, or by hand if no joint fit is
# wanted); then the restarts (E300, E331) and the two _from_old fits.
# GPUs (agreed with the RL session 11-25): at most one fit of mine at a time on GPU 0, started when it has room;
# a second worker takes fits on GPU 1 only when GPU 1 has room and no other user's process has been on it for 30 min.
# Bmad probes one at a time (56 workers); a probe is scored on GPU 0 beside the fits (scoring takes about 3 GB).
# Rerunning skips finished fits and probes.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-fits bash scripts/stageG_nolatent_fits.sh \
#     > results/stageG/logs/nolatent_fits.log 2>&1 < /dev/null &
set -u
GPU=0                       # for the lib's exports only; every step below sets its own GPU
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
MODEL=cnf_h_long_nolatent_boxcentre
BUNDLE=models/c_h_long_nolatent_ema
NEED_FIT=47000              # MiB free on a GPU before a fit starts there (a fit takes about 45 GB)
NEED_SCORE=4000             # MiB free on GPU 0 before a probe is scored there (measured: 2.2 GB reserved)
COMMON="--variant A --model $MODEL --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --charge-model pulses --no-row-correction"
CE300="--sessions E300 $COMMON --veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
CE331="--sessions E331 $COMMON --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --base E331 drive_fraction 0.692 --box-bounds E331"
for M in S1EL_xOffset S1EL_yOffset S2EL_xOffset S2EL_yOffset S2ER_xOffset S2ER_yOffset S1ER_xOffset S1ER_yOffset; do
  CE300="$CE300 --sigma E300 $M 0.001"; CE331="$CE331 --sigma E331 $M 0.001"
done
OLD_E300=E300_H_long_e331conv_pulses_norowcorr
OLD_E331=E331_H_long_limits_psdl1_gain088_pulses_norowcorr
FIRST="E300_H_long_nolatent_norowcorr_prior E331_H_long_nolatent_norowcorr_prior"
LATER=""
for S in E300 E331; do for K in r1 r2 r3; do LATER="$LATER ${S}_H_long_nolatent_norowcorr_$K"; done; done
LATER="$LATER E300_H_long_nolatent_norowcorr_from_old E331_H_long_nolatent_norowcorr_from_old"
JOBS="$FIRST $LATER"
. scripts/stageG_efb_chain_lib.sh
Q=results/stageG/logs/nolatent_queue
mkdir -p $Q
rm -rf $Q/*.claim $Q/*.gave_up $Q/workers_done

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
others_on() {               # a compute process of another user on GPU $1
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $1); do
    [ "$(ps -o user= -p $p 2> /dev/null | tr -d ' ')" = "$USER" ] || return 0
  done
  return 1
}
gpu_ok() {                  # room for a fit on GPU $1; GPU 1 only after 30 min without another user's process on it
  local i
  [ "$(gpu_free $1)" -ge $NEED_FIT ] 2> /dev/null || return 1
  [ $1 = 0 ] && return 0
  for i in $(seq 30); do
    others_on $1 && return 1
    [ "$(gpu_free $1)" -ge $NEED_FIT ] 2> /dev/null || return 1
    sleep 60
  done
  return 0
}
check() {                   # the day's three-iteration code-path check and table of input limits, once (C is set)
  local S=$1 SM=smoke_${1}_H_long_nolatent_norowcorr
  (
    flock 9
    [ -f results/stageE/fits/$SM.json ] && exit 0
    $PY scripts/run_stageE_fit.py $C --iters 3 --tag $SM > $L/fit_$SM.log 2>&1 \
      && $PY scripts/stageG_efb_input_limits.py results/stageE/fits/$SM.json > $L/input_limits_$SM.log 2>&1 \
      || { log "$S code-path check stopped (see $L/fit_$SM.log, $L/input_limits_$SM.log)"; rm -f results/stageE/fits/$SM.json; exit 1; }
    grep -q '"row_correction": false' results/stageE/fits/$SM.json && grep -q '"charge_model": "pulses"' results/stageE/fits/$SM.json \
      && grep -q "\"model\": \"$MODEL\"" results/stageE/fits/$SM.json || { log "$S code-path check: settings not recorded as asked"; exit 1; }
    log "$S code-path check passed: $(grep "restart 0: img" $L/fit_$SM.log | cut -c1-110); $(grep -c OUT $L/input_limits_$SM.log) lines with OUT in the limits table (1 = the legend only)"
  ) 9> $Q/check_$S.lock
}
run_fit() {
  local T=$1 S=${1%%_*} K=${1##*_} X="" OLD START
  [ $S = E300 ] && C=$CE300 || C=$CE331
  check $S || return 1
  case $K in
    r[0-9]) X="--seed0 ${K#r}" ;;
    old)
      [ $S = E300 ] && OLD=$OLD_E300 || OLD=$OLD_E331
      START=results/stageE/fits/${T}_start.json
      done_fit $OLD || { log "$T: the current surrogate's fit $OLD has no result, start state not made"; return 1; }
      if [ ! -f $START ]; then
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_carry_state.py results/stageE/fits/$OLD.json \
          results/stageE/fits/smoke_${S}_H_long_nolatent_norowcorr.json --out $START > $L/carry_state_$T.log 2>&1 \
          || { log "$T: start state not made (see $L/carry_state_$T.log)"; return 1; }
        log "$T start state: $(tail -n 1 $L/carry_state_$T.log | cut -c1-140)"
      fi
      X="--init-state $START" ;;
  esac
  fit $T $X
}
take() {                    # GPU, then fits: takes each unclaimed fit in turn whenever the GPU has room
  local G=$1 T
  shift
  for T in "$@"; do
    while :; do
      done_fit $T && continue 2
      [ -d $Q/$T.claim ] && continue 2
      gpu_ok $G && break
      sleep 60
    done
    mkdir $Q/$T.claim 2> /dev/null || continue
    log "$T on GPU $G"
    run_fit $T || log "$T: no result"
  done
}
worker() {
  export CUDA_VISIBLE_DEVICES=$1
  take $1 $FIRST
  [ -f $Q/joint_done ] || log "GPU $1: prior-state fits taken; waiting for the joint fit ($Q/joint_done)"
  until [ -f $Q/joint_done ]; do sleep 60; done
  take $1 $LATER
}
pname() { echo "s2e_efb_probe_${1%%_*}_nolatent_norowcorr_${1#*_norowcorr_}"; }
nprobe() {                  # the lib's probe, with the scoring on GPU 0 once it has room
  local NAME=$1 TAG=$2
  [ -f data/$NAME/score.json ] && return 0
  if [ ! -f $Q/$NAME.tracked ]; then
    until ! pgrep -u $USER -f "[i]njector_campaign |[s]tageG_efb_make_probe|[s]tageG_campaign_run_cleanenv" > /dev/null; do sleep 30; done
    if [ ! -f data/$NAME/manifest.json ]; then
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 \
        --point fit results/stageE/fits/$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; return 1; }
    fi
    log "$NAME tracking started"
    systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
    log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
    touch $Q/$NAME.tracked
  fi
  until [ "$(gpu_free 0)" -ge $NEED_SCORE ] 2> /dev/null; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 $PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
  [ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; return 1; }
}
tracker() {                 # a Bmad probe for every finished fit, in queue order, until the workers are done
  local T WD BUSY
  while :; do
    WD=0; [ -f $Q/workers_done ] && WD=1
    BUSY=0
    for T in $JOBS; do
      [ -f data/$(pname $T)/score.json ] || [ -f $Q/$(pname $T).gave_up ] && continue
      done_fit $T || continue
      BUSY=1
      nprobe $(pname $T) $T || touch $Q/$(pname $T).gave_up
    done
    [ $WD = 1 ] && [ $BUSY = 0 ] && break
    sleep 60
  done
}

log "waiting for the bundle $BUNDLE"
until [ -f $BUNDLE/bundle.yaml ]; do sleep 60; done
sleep 30
grep -q '"beam_latent_dim": 0' $BUNDLE/run.json || { log "the bundle's training settings do not say beam_latent_dim 0; stopped"; exit 1; }
cmp -s $BUNDLE/norm.json models/c_h_long_ema/norm.json || { log "the bundle's input ranges differ from the current model's (norm.json); stopped"; exit 1; }
log "bundle there: no beam latent, input ranges identical to the current model's"
[ "${1:-}" = "check" ] && exit 0
worker 0 & W0=$!
worker 1 & W1=$!
tracker & TR=$!
wait $W0 $W1
touch $Q/workers_done
wait $TR
log "chain ended"
