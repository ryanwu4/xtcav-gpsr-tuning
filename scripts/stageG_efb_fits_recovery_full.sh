#!/bin/bash
# Second known-answer recovery in the standing set-up (11-20, my addition while Ryan is away; docs/stageG_log.md
# 11-20): a truth that HAS movement outside the identified directions. The first recovery
# (scripts/stageG_efb_fits_recovery.sh) used the reduced fit as the truth, which by construction has none, so it
# could not show what the reduction does to real movement of the solenoid, S3EL, laser timing and the FF settings.
#   Truth: the Bmad images of the full standing fit E331_H_long_limits_psdl1_gain088 at its 237 fitted steps
#   (results/stageG/truth/full_1119; solenoid -1.66, S3EL +1.40, laser timing -0.90 sigma among its inputs).
#   1. recovery fit E331_R_full1119 from the usual start state (without run 16035)
#   2. its reduction: sensitivity at its fitted state, projected start, restricted fit E331_R_full1119_sub05f_from_fit
#   3. scores against the known answer and Bmad probes of both recovered states (scored against the truth images)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1120d bash scripts/stageG_efb_fits_recovery_full.sh 0 \
#     > results/stageG/logs/efb_fits_recovery_full.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TRUTH=results/stageG/truth/full_1119
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --e331-targets $TRUTH"
. scripts/stageG_efb_chain_lib.sh
FIT=E331_R_full1119
RED=${FIT}_sub05f_from_fit
START=results/stageE/fits/${FIT}_projected_fitted_start.json
TSUB=$ID/subspace_E331_H_long_limits_psdl1_gain088_fitted_cut0.05.json      # the directions taken at the truth's state
score() { $PY scripts/stageG_recovery_score.py results/stageE/fits/$1.json $TRUTH --subspace $TSUB > $L/recovery_$1.log 2>&1; log "recovery score $1: $(tail -n 1 $L/recovery_$1.log | cut -c1-260)"; }
fit $FIT --init-state results/stageE/fits/E331_H_long_under_delay_start_no16035.json || { log "chain stopped"; exit 1; }
score $FIT
probe s2e_efb_probe_E331_R_full1119 $FIT &
sens $FIT fitted ${FIT}_fitted && start $FIT ${FIT}_fitted $START \
  && fit $RED --init-state $START --subspace $ID/subspace_${FIT}_fitted_cut0.05.json 30 \
  && { score $RED; wait; probe s2e_efb_probe_E331_R_full1119_sub05f_from_fit $RED; }
wait
log "chain ended"
