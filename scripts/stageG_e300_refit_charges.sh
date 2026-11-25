#!/bin/bash
# E300 alone refitted with the corrected charge model (Ryan 11-24; docs/stageG_log.md 11-23 10:30 and 11-24 19:29).
# The fit's model gave the drive the drive-fraction input as its charge share; in the simulation the input is the
# height of the drive laser pulse, so the share is f sd / (f sd + (1 - f) sw) (--charge-model pulses, fit.py
# charges_from_pulses). Ryan's decisions for this refit: the signed-off set-up of scripts/stageG_e300_fits.sh and its
# priors unchanged (the drive-fraction input 0.65 +- 0.05 is then a share of 0.72 +- 0.065 with the pulse lengths),
# only the charge model changed, and two starts.
#   0. three-iteration code-path check and the table of input limits (not a fit)
#   1. full fit E300_H_long_e331conv_pulses from the prior state, as the last fit started
#   2. its Bmad probe data/s2e_efb_probe_E300_pulses (in the background)
#   3. full fit E300_H_long_e331conv_pulses_from_fit from the last fit's state (E300_H_long_e331conv)
#   4. its Bmad probe data/s2e_efb_probe_E300_pulses_from_fit
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e300-refit-charges bash scripts/stageG_e300_refit_charges.sh 0 \
#     > results/stageG/logs/e300_refit_charges.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E300 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
C="$C --charge-model pulses"
. scripts/stageG_efb_chain_lib.sh
OLD=E300_H_long_e331conv
FIT=${OLD}_pulses
if [ ! -f results/stageE/fits/smoke_$FIT.json ]; then
  $PY scripts/run_stageE_fit.py $C --iters 3 --tag smoke_$FIT > $L/fit_smoke_$FIT.log 2>&1 \
    && $PY scripts/stageG_efb_input_limits.py results/stageE/fits/smoke_$FIT.json > $L/input_limits_smoke_$FIT.log 2>&1 \
    || { log "code-path check failed (see $L/fit_smoke_$FIT.log, $L/input_limits_smoke_$FIT.log)"; exit 1; }
  grep -q '"charge_model": "pulses"' results/stageE/fits/smoke_$FIT.json || { log "code-path check: charge model not recorded"; exit 1; }
  log "code-path check passed"
fi
[ "${2:-}" = "check" ] && exit 0
fit $FIT || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E300_pulses $FIT &
fit ${FIT}_from_fit --init-state results/stageE/fits/$OLD.json || { wait; log "chain stopped"; exit 1; }
wait
probe s2e_efb_probe_E300_pulses_from_fit ${FIT}_from_fit
log "chain ended"
