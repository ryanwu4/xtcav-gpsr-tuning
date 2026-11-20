#!/bin/bash
# Restarts of the reduced fit in the standing set-up (Ryan 11-19 23:38 / 11-20; docs/stageG_log.md 11-20): is the end
# point of the restricted fit reproducible? Three restricted fits of E331_H_long_limits_psdl1_gain088 (same options,
# same fitted-state directions, weight 30), each from that fit projected onto the directions plus a random step
# inside them (0.3 prior sigma per direction) and per-run L1 / L2 shifts jittered by 0.5 deg
# (scripts/stageG_efb_projected_start.py --jitter 0.3 --seed 1..3), each with its Bmad probe.
#   -> results/stageE/fits/E331_H_long_limits_psdl1_gain088_sub05f_from_fit_r{1,2,3}.json
#      data/s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit_r{1,2,3}
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1120a bash scripts/stageG_efb_fits_restarts.sh 0 \
#     > results/stageG/logs/efb_fits_restarts.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
. scripts/stageG_efb_chain_lib.sh
FIT=E331_H_long_limits_psdl1_gain088
SUB=$ID/subspace_${FIT}_fitted_cut0.05.json
for r in 1 2 3; do
  START=results/stageE/fits/${FIT}_projected_fitted_start_j$r.json
  TAG=${FIT}_sub05f_from_fit_r$r
  if [ ! -f $START ]; then
    $PY scripts/stageG_efb_projected_start.py --fit results/stageE/fits/$FIT.json --subspace $SUB --jitter 0.3 --seed $r --out $START > $L/projected_start_${FIT}_j$r.log 2>&1
    [ -f $START ] || { log "start state $r stopped without a result (see $L/projected_start_${FIT}_j$r.log)"; continue; }
    log "start state $r done: $(grep "jittered start" $L/projected_start_${FIT}_j$r.log | cut -c1-120)"
  fi
  fit $TAG --init-state $START --subspace $SUB 30 && { probe s2e_efb_probe_E331_limits_psdl1_gain088_sub05f_from_fit_r$r $TAG & }
done
wait
log "chain ended"
