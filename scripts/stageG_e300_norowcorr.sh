#!/bin/bash
# E300 alone refitted with NO row correction on any side (Ryan 11-25; docs/stageG_log.md 11-25 07:42 and 08:00).
# Until now every E300 image, measured and modelled, had each energy row centred on its own TCAV-off x centre, so the
# fit never saw the bend of x over energy; the measured beam bends less than Bmad's at the fitted state. Here the
# measured targets are the variant 'none' and the model's row correction is off (--no-row-correction), so the bend is
# in the streaked images and in the TCAV-off channel. Ryan's decisions: test on E300; the mover prior widened from
# 0 +- 0.75 mm to 0 +- 1 mm (limits at 2 sigma = the surrogate's +-2 mm); everything else as the corrected fit
# (scripts/stageG_e300_refit_charges.sh). The second start (the prior state) is the assistant's addition.
#   0. three-iteration code-path check and the table of input limits (not a fit)
#   1. start state: the corrected fit (from the last fit's state) carried to this set-up at the same physical inputs
#   2. full fit E300_H_long_e331conv_pulses_norowcorr from that state
#   3. its Bmad probe data/s2e_efb_probe_E300_norowcorr (in the background)
#   4. full fit E300_H_long_e331conv_pulses_norowcorr_prior from the prior state
#   5. its Bmad probe data/s2e_efb_probe_E300_norowcorr_prior
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e300-norowcorr bash scripts/stageG_e300_norowcorr.sh 0 \
#     > results/stageG/logs/e300_norowcorr.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E300 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
C="$C --charge-model pulses --no-row-correction"
for M in S1EL_xOffset S1EL_yOffset S2EL_xOffset S2EL_yOffset S2ER_xOffset S2ER_yOffset S1ER_xOffset S1ER_yOffset; do C="$C --sigma E300 $M 0.001"; done
. scripts/stageG_efb_chain_lib.sh
OLD=E300_H_long_e331conv_pulses_from_fit
FIT=E300_H_long_e331conv_pulses_norowcorr
START=results/stageE/fits/${FIT}_start.json
if [ ! -f results/stageE/fits/smoke_$FIT.json ]; then
  $PY scripts/run_stageE_fit.py $C --iters 3 --tag smoke_$FIT > $L/fit_smoke_$FIT.log 2>&1 \
    && $PY scripts/stageG_efb_input_limits.py results/stageE/fits/smoke_$FIT.json > $L/input_limits_smoke_$FIT.log 2>&1 \
    || { log "code-path check failed (see $L/fit_smoke_$FIT.log, $L/input_limits_smoke_$FIT.log)"; exit 1; }
  grep -q '"row_correction": false' results/stageE/fits/smoke_$FIT.json || { log "code-path check: row correction switch not recorded"; exit 1; }
  grep -q '"charge_model": "pulses"' results/stageE/fits/smoke_$FIT.json || { log "code-path check: charge model not recorded"; exit 1; }
  log "code-path check passed: $(grep -c OUT $L/input_limits_smoke_$FIT.log) lines with OUT in the limits table (1 = the legend only)"
fi
if [ ! -f $START ]; then
  CUDA_VISIBLE_DEVICES="" $PY scripts/stageG_carry_state.py results/stageE/fits/$OLD.json results/stageE/fits/smoke_$FIT.json --out $START > $L/carry_state_$FIT.log 2>&1 \
    || { log "start state not made (see $L/carry_state_$FIT.log)"; exit 1; }
  log "start state: $(tail -n 1 $L/carry_state_$FIT.log | cut -c1-160)"
fi
[ "${2:-}" = "check" ] && exit 0
fit $FIT --init-state $START || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E300_norowcorr $FIT &
fit ${FIT}_prior || { wait; log "chain stopped"; exit 1; }
wait
probe s2e_efb_probe_E300_norowcorr_prior ${FIT}_prior
log "chain ended"
