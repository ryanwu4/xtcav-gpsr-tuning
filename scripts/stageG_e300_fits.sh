#!/bin/bash
# E300 alone on the energy-frame surrogate, as a check of the E331 results on another day (Ryan 11-22; docs/stageG_log.md
# 11-22 23:26 and the entries before it). E300 in the E331 convention, set-up signed off by Ryan on 11-22:
#   - each run's BC14 bunch-length peak at -33.0 deg with the gain pivot there, L1 from the klystron readbacks
#     (--e300-bc14-peg); L1 session offset N(+0.5, 1), L2 session offset N(-2, 2) (from E300's own offset map);
#     scan gain N(0.88, 0.1); limits at 2 sigma on every setting; FF correctors 0 +- 0.015 kG.m; streak +- 10 % about the
#     dedicated calibration
#   - laser pulses 1.56 / 2.15 ps +- 0.3 (04-15 injector-TCAV lengths), delay 9 +- 1 ps, drive-fraction input 0.65 +- 0.05,
#     charge 1637 pC (toroid), solenoid at its readback (0.395, scale -0.24688); sextupoles, launch and FF quads at the
#     04-15 readbacks +- 1 %, Q6E -145 kG; heater off
# Steps, as for the standing E331 fit (scripts/stageG_efb_fits_psdl_gain.sh):
#   0. three-iteration code-path check of the set-up and the table of its input limits (not a fit)
#   1. full fit E300_H_long_e331conv from the prior state
#   2. its Bmad probe data/s2e_efb_probe_E300_e331conv (in the background)
#   3. sensitivity at its fitted state, start state = the fit projected onto those directions (5 % cut)
#   4. the reduced fit from that start, E300_H_long_e331conv_sub05f_from_fit (weight 30)
#   5. its Bmad probe data/s2e_efb_probe_E300_e331conv_sub05f_from_fit
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e300-fits bash scripts/stageG_e300_fits.sh 0 \
#     > results/stageG/logs/e300_fits.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E300 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
. scripts/stageG_efb_chain_lib.sh
FIT=E300_H_long_e331conv
RED=${FIT}_sub05f_from_fit
START=results/stageE/fits/${FIT}_projected_fitted_start.json
if [ ! -f results/stageE/fits/smoke_$FIT.json ]; then
  $PY scripts/run_stageE_fit.py $C --iters 3 --tag smoke_$FIT > $L/fit_smoke_$FIT.log 2>&1 \
    && $PY scripts/stageG_efb_input_limits.py results/stageE/fits/smoke_$FIT.json > $L/input_limits_smoke_$FIT.log 2>&1 \
    || { log "code-path check failed (see $L/fit_smoke_$FIT.log, $L/input_limits_smoke_$FIT.log)"; exit 1; }
  log "code-path check passed"
fi
[ "${2:-}" = "check" ] && exit 0
fit $FIT || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E300_e331conv $FIT &
sens $FIT fitted ${FIT}_fitted && start $FIT ${FIT}_fitted $START \
  && fit $RED --init-state $START --subspace $ID/subspace_${FIT}_fitted_cut0.05.json 30 \
  && { wait; probe s2e_efb_probe_E300_e331conv_sub05f_from_fit $RED; }
wait
log "chain ended"
