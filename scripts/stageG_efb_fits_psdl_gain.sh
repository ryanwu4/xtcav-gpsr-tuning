#!/bin/bash
# Fit with Ryan's 11-19 decisions after Zack's answers (docs/stageG_log.md 11-19 18:13 and the entry after it), then
# its reduction to the directions the images pin down, by the procedure that gave the best Bmad agreement on 11-19:
#   1. fit E331_H_long_limits_psdl1_gain088: the set-up of the fit with every machine input limited to 2 sigma
#      (scripts/stageG_efb_fit_limits.sh), with
#        - the two extrapolated E331 cathode delays at 1 ps per PSDL unit: 8.16 / 7.16 / 9.16 ps (were 8.16 / 7.41 /
#          8.91; now the default of run_stageE_fit.py --e331-delay-tcav0)
#        - scan-gain prior N(0.88, 0.1), hard limits 0.68 .. 1.08 (was N(1, 0.3)); 0.1 is the width of the 11-18
#          plan's fit B, my choice for Ryan to confirm
#      from the usual start state (its per-run gains kept, two clipped to 0.70).
#   2. its Bmad probe data/s2e_efb_probe_E331_limits_psdl1_gain088 (in the background; waits for other campaigns)
#   3. sensitivity at its fitted state, start state = the fit projected onto those directions (5 % cut)
#   4. the restricted fit from that start, E331_H_long_limits_psdl1_gain088_sub05f_from_fit (weight 30)
#   5. its Bmad probe data/s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1119c bash scripts/stageG_efb_fits_psdl_gain.sh 0 \
#     > results/stageG/logs/efb_fits_psdl_gain.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
. scripts/stageG_efb_chain_lib.sh
FIT=E331_H_long_limits_psdl1_gain088
RED=${FIT}_sub05f_from_fit
START=results/stageE/fits/${FIT}_projected_fitted_start.json
fit $FIT --init-state results/stageE/fits/E331_H_long_under_delay_start.json || { log "chain stopped"; exit 1; }
probe s2e_efb_probe_E331_limits_psdl1_gain088 $FIT &
sens $FIT fitted ${FIT}_fitted && start $FIT ${FIT}_fitted $START \
  && fit $RED --init-state $START --subspace $ID/subspace_${FIT}_fitted_cut0.05.json 30 \
  && { wait; probe s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit $RED; }
wait
log "chain ended"
