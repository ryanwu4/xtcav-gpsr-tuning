#!/bin/bash
# Restricted fits with the long no-latent surrogate: how far does a fit get with only the inputs that came out the same
# from every start (Ryan 11-26: "when just robust corrections are kept, do the fits improve and by how much?";
# docs/stageG_log.md 11-26). Per day two fits, each one schedule of 240 iterations from the prior start, every other
# option as the single-day fits of scripts/stageG_nolatent_fits.sh:
#   <S>_H_long_nolatent_norowcorr_nomachine_iters240    every machine input held at its prior centre; only the usual
#                                                       non-machine parameters are fitted (L1 / L2 offsets and per-run
#                                                       shifts, scan gains, streak, energy scale, final-focus settings)
#   <S>_H_long_nolatent_norowcorr_robustonly_iters240   the robust inputs free, the others held at their prior centres
# Robust = same sign in every single-day fit, spread under half the mean, and kept by the joint fit (table of 11-26):
#   E300  S2EL strength, drive fraction, drive pulse length, S1ER strength, charge
#   E331  solenoid, S1EL strength, drive pulse length, delay between the pulses, drive fraction, L0B phase,
#         S2ER mover y, laser spot size
# run_stageE_fit.py cannot run with no fitted input, so the first fit leaves the laser truncation radius free with a
# prior width of 1e-6 (it cannot move).
# Then the Bmad probe of each fit (the queue's routine: one tracking at a time, scored on GPU 0).
# GPU 0, one fit at a time, when it has room for a fit.
# Arguments: SESSION...
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-restricted bash scripts/stageG_nolatent_restricted.sh E300 E331 \
#     >> results/stageG/logs/nolatent_restricted.log 2>&1 < /dev/null &
set -u
GPU=0
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
ONE=distgen:r_dist:truncation_radius:value
ROB_E300="S2ELkG drive_fraction distgen:t_dist:dists:d2:sigma_t:value S1ER_dkG distgen:total_charge:value"
ROB_E331="SOL10111:solenoid_field_scale S1ELkG distgen:t_dist:dists:d2:sigma_t:value distgen:t_dist:dists:d2:avg_t:value drive_fraction L0BPhaseSet S2ER_yOffset distgen:r_dist:sigma_xy:value"
others() {       # others "KEEP ..." : the fitted inputs of session $S that are not in the list
  local K OUT=""
  for K in $ALLK; do case " $1 " in *" $K "*) ;; *) OUT="$OUT $K" ;; esac; done
  echo $OUT
}
for S in "$@"; do
  [ $S = E300 ] && { C="--sessions E300 --variant A $ALL $SE300"; ROB=$ROB_E300; } || { C="--sessions E331 --variant A $ALL $SE331"; ROB=$ROB_E331; }
  ALLK=$($PY -c "import json; d = json.load(open('results/stageE/fits/${S}_H_long_nolatent_norowcorr_prior.json')); print(' '.join(d['fits'][0]['pulls']['$S']))")
  [ $(echo $ALLK | wc -w) = 32 ] || { log "$S: the list of fitted inputs was not read (32 expected); stopped"; exit 1; }
  for V in nomachine robustonly; do
    T=${S}_H_long_nolatent_norowcorr_${V}_iters240
    until done_fit $T || gpu_ok 0; do sleep 60; done
    if [ $V = nomachine ]; then
      fit $T --iters 240 --freeze-knobs $(others "$ONE") --sigma $S $ONE 1e-6 || log "$T: no result"
    else
      fit $T --iters 240 --freeze-knobs $(others "$ROB") || log "$T: no result"
    fi
  done
done
for S in "$@"; do
  for V in robustonly nomachine; do
    T=${S}_H_long_nolatent_norowcorr_${V}_iters240
    done_fit $T || continue
    nprobe s2e_efb_probe_${S}_nolatent_norowcorr_${V}_iters240 $T || log "probe of $T: no score"
  done
done
log "chain ended"
