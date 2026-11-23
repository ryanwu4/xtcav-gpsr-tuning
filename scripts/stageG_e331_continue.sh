#!/bin/bash
# E331 alone, fitted on from the standing full fit (E331_H_long_limits_psdl1_gain088) with the same set-up. The joint
# fit with separate machine states improved E331 in every run (fitted-step image distance 0.654 -> 0.611, confirmed in
# Bmad), with two things changed at once: a further full fit's time, and the image blur shared with E300 (streaked blur
# 2.93, 3.29 px alone; 2.47, 4.17 px joint). This run has only the first, so it tells which of the two gives the gain.
# Set-up as scripts/stageG_efb_fits_psdl_gain.sh; no Bmad probe (the joint fit's E331 half is probed).
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e331-continue bash scripts/stageG_e331_continue.sh 0 \
#     > results/stageG/logs/e331_continue.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
. scripts/stageG_efb_chain_lib.sh
FIT=E331_H_long_limits_psdl1_gain088
fit ${FIT}_cont --init-state results/stageE/fits/$FIT.json || { log "stopped"; exit 1; }
log "ended"
