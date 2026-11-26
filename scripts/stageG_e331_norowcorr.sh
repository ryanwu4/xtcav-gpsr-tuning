#!/bin/bash
# E331 alone refitted with NO row correction on any side (Ryan 11-25 19:36: "Lets try without row correction for
# everything. wider mover prior is good."; docs/stageG_log.md 11-25 10:28 for the E300 test). Until now the runs at the
# TCAV-off run's setpoint (16021, 16022) and the TCAV-off run 16035 had each energy row centred on 16035's TCAV-off x
# centre, measured and modelled; the other ten runs never had it. Here no run has it: the measured targets of all runs
# are the variant 'none' (16021 / 16022 built 11-25) and the model's row correction is off (--no-row-correction).
# The mover prior goes from 0 +- 0.75 mm to 0 +- 1 mm as for E300 (limits at 2 sigma = the surrogate's +-2 mm).
# Everything else as the corrected-charge refit (scripts/stageG_e331_refit_charges.sh), the share prior centre kept at
# the logbook value (drive fraction 0.692). One start only: GPU 0 is shared with the RL session tonight and the fits
# are repeated with the new surrogate from several starts later tonight (scripts/stageG_nolatent_fits.sh).
#   0. three-iteration code-path check and the table of input limits (not a fit)
#   1. start state: the corrected-charge refit carried to this set-up at the same physical inputs
#   2. full fit E331_H_long_limits_psdl1_gain088_pulses_norowcorr from that state
#   3. its Bmad probe data/s2e_efb_probe_E331_norowcorr
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e331-norowcorr bash scripts/stageG_e331_norowcorr.sh 0 \
#     > results/stageG/logs/e331_norowcorr.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
C="$C --charge-model pulses --base E331 drive_fraction 0.692 --box-bounds E331 --no-row-correction"
for M in S1EL_xOffset S1EL_yOffset S2EL_xOffset S2EL_yOffset S2ER_xOffset S2ER_yOffset S1ER_xOffset S1ER_yOffset; do C="$C --sigma E331 $M 0.001"; done
. scripts/stageG_efb_chain_lib.sh
OLD=E331_H_long_limits_psdl1_gain088_pulses
FIT=E331_H_long_limits_psdl1_gain088_pulses_norowcorr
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
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_carry_state.py results/stageE/fits/$OLD.json results/stageE/fits/smoke_$FIT.json \
    --out $START > $L/carry_state_$FIT.log 2>&1 || { log "start state not made (see $L/carry_state_$FIT.log)"; exit 1; }
  log "start state: $(tail -n 1 $L/carry_state_$FIT.log | cut -c1-160)"
fi
[ "${2:-}" = "check" ] && exit 0
fit $FIT --init-state $START || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E331_norowcorr $FIT
log "chain ended"
