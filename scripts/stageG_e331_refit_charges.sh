#!/bin/bash
# E331 alone refitted with the corrected charge model (Ryan 11-24; docs/stageG_log.md 11-24). As the E300 refit
# (scripts/stageG_e300_refit_charges.sh): --charge-model pulses, the drive's charge share from the pulse heights and
# lengths. Set-up otherwise that of the standing E331 fit (scripts/stageG_e331_continue.sh), with two changes:
#   - the drive-fraction input's prior centre 0.75 -> 0.692, which is the logbook's charge share of 0.73 at the prior
#     pulse lengths 2.24 / 1.86 ps under the corrected formula (Ryan agreed 11-24); width unchanged (0.0346)
#   - --box-bounds E331 (as E300 has): with the new centre the 2 sigma lower limit (0.623) would leave the surrogate's
#     range (0.64); the drive fraction's limits become 0.64 .. 0.761, no other limit moves by more than 0.04 kG
# Start: the continued full fit (E331_H_long_limits_psdl1_gain088_cont, the best E331 state) carried over at the same
# physical inputs (scripts/stageG_carry_state.py), since the stored raw values are about the old centre.
#   0. three-iteration code-path check and the table of input limits (not a fit)
#   1. the start state E331_H_long_limits_psdl1_gain088_pulses_start.json
#   2. full fit E331_H_long_limits_psdl1_gain088_pulses from it
#   3. its Bmad probe data/s2e_efb_probe_E331_pulses (waits for a running tracking campaign)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e331-refit-charges bash scripts/stageG_e331_refit_charges.sh 0 \
#     > results/stageG/logs/e331_refit_charges.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
C="$C --charge-model pulses --base E331 drive_fraction 0.692 --box-bounds E331"
. scripts/stageG_efb_chain_lib.sh
OLD=E331_H_long_limits_psdl1_gain088_cont
FIT=E331_H_long_limits_psdl1_gain088_pulses
START=results/stageE/fits/${FIT}_start.json
if [ ! -f results/stageE/fits/smoke_$FIT.json ]; then
  $PY scripts/run_stageE_fit.py $C --iters 3 --tag smoke_$FIT > $L/fit_smoke_$FIT.log 2>&1 \
    && $PY scripts/stageG_efb_input_limits.py results/stageE/fits/smoke_$FIT.json > $L/input_limits_smoke_$FIT.log 2>&1 \
    || { log "code-path check failed (see $L/fit_smoke_$FIT.log, $L/input_limits_smoke_$FIT.log)"; exit 1; }
  grep -q '"charge_model": "pulses"' results/stageE/fits/smoke_$FIT.json || { log "code-path check: charge model not recorded"; exit 1; }
  log "code-path check passed: $(grep -c OUT $L/input_limits_smoke_$FIT.log) lines with OUT in the limits table (1 = the legend only)"
fi
if [ ! -f $START ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 $PY scripts/stageG_carry_state.py results/stageE/fits/$OLD.json results/stageE/fits/smoke_$FIT.json \
    --out $START > $L/carry_state_$FIT.log 2>&1 || { log "start state not made (see $L/carry_state_$FIT.log)"; exit 1; }
  log "start state: $(tail -n 1 $L/carry_state_$FIT.log | cut -c1-120)"
fi
[ "${2:-}" = "check" ] && exit 0
fit $FIT --init-state $START || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E331_pulses $FIT
log "chain ended"
