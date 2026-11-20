#!/bin/bash
# Known-answer recovery in the standing set-up (Ryan 11-19 23:38 / 11-20; docs/stageG_log.md 11-20), after the
# restarts chain has finished its current fit.
#   0. wait until the restarts chain (scripts/stageG_efb_fits_restarts.sh) has finished its fit, then run the two
#      restarts whose start state failed there (seeds 1 and 2: the jitter left an input limit; the start-state
#      script now keeps within 0.9 of the limits), each with its Bmad probe.
#   Truth: the Bmad images of the reduced fit E331_H_long_limits_psdl1_gain088_sub05f_from_fit at its 237 fitted
#   steps (results/stageG/truth/reduced_1119, scripts/stageG_truth_targets.py from its probe); its inputs and per-run
#   settings are the known answer.
#   1. recovery fit E331_R_reduced1119: the standing set-up fitted to those images from the usual start state
#      (without run 16035, which has no truth target)
#   2. its reduction: sensitivity at its fitted state, start = its projection onto the directions, restricted fit
#      E331_R_reduced1119_sub05f_from_fit
#   3. scores against the known answer (scripts/stageG_recovery_score.py -> <fit>.recovery.json) and the Bmad probes
#      of both recovered states (scored against the truth images)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1120b bash scripts/stageG_efb_fits_recovery.sh 0 \
#     > results/stageG/logs/efb_fits_recovery.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
SF=E331_H_long_limits_psdl1_gain088
R3=results/stageE/fits/${SF}_sub05f_from_fit_r3.json
until ! pgrep -u rwu4 -f "[s]tageG_efb_fits_restarts.sh" > /dev/null || { [ -f $R3 ] && grep -q '"score_full"' $R3; }; do sleep 60; done
TRUTH=results/stageG/truth/reduced_1119
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --e331-targets $TRUTH"
. scripts/stageG_efb_chain_lib.sh
C0=$C
C=${C0% --e331-targets *}                                 # the restarts fit the measured images
SSUB=$ID/subspace_${SF}_fitted_cut0.05.json
for r in 1 2; do
  JS=results/stageE/fits/${SF}_projected_fitted_start_j$r.json
  if [ ! -f $JS ]; then
    $PY scripts/stageG_efb_projected_start.py --fit results/stageE/fits/$SF.json --subspace $SSUB --jitter 0.3 --seed $r --out $JS > $L/projected_start_${SF}_j$r.log 2>&1
    [ -f $JS ] || { log "start state $r stopped without a result (see $L/projected_start_${SF}_j$r.log)"; continue; }
    log "start state $r done: $(grep "jittered start" $L/projected_start_${SF}_j$r.log | cut -c1-120)"
  fi
  fit ${SF}_sub05f_from_fit_r$r --init-state $JS --subspace $SSUB 30 && { probe s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit_r$r ${SF}_sub05f_from_fit_r$r & }
done
C=$C0
FIT=E331_R_reduced1119
RED=${FIT}_sub05f_from_fit
START=results/stageE/fits/${FIT}_projected_fitted_start.json
TSUB=$ID/subspace_E331_H_long_limits_psdl1_gain088_fitted_cut0.05.json      # the directions the truth lies in
score() { $PY scripts/stageG_recovery_score.py results/stageE/fits/$1.json $TRUTH --subspace $TSUB > $L/recovery_$1.log 2>&1; log "recovery score $1: $(tail -n 1 $L/recovery_$1.log | cut -c1-260)"; }
fit $FIT --init-state results/stageE/fits/E331_H_long_under_delay_start_no16035.json || { log "chain stopped"; exit 1; }
score $FIT
probe s2e_efb_probe_E331_R_reduced1119 $FIT &
sens $FIT fitted ${FIT}_fitted && start $FIT ${FIT}_fitted $START \
  && fit $RED --init-state $START --subspace $ID/subspace_${FIT}_fitted_cut0.05.json 30 \
  && { score $RED; wait; probe s2e_efb_probe_E331_R_reduced1119_sub05f_from_fit $RED; }
wait
log "chain ended"
