#!/bin/bash
# E300 on the energy-frame surrogate, preparation without a fit (Ryan 11-22; docs/stageG_log.md 11-22): where do the
# three E300 scans sit in L1 / L2 when E300 is set up in the E331 convention?
#   1. set-up carriers: run_stageE_fit.py for 3 iterations (not fits; they only carry the set-up into the map), E300 with
#      the E331 options (FF correctors 0 +- 0.015 kG.m, scan gain N(0.88, 0.1), limits at 2 sigma, L1 / L2 session offsets),
#      each run's BC14 peak at -33.0 deg with L1 from the klystron readbacks (--e300-bc14-peg), charge 1637 pC (toroid), and
#        default        laser pulses 1.17 / 1.17 ps, drive-fraction input 0.75 (the set-up of the old fits)
#        pulses         pulses matched to the 04-15 injector lengths, 1.56 / 2.15 ps, drive-fraction input 0.75
#        pulses_f065    the same pulses, drive-fraction input 0.65 (drive charge share 0.72, the 04-15 logbook)
#   2. stageG_efb_anchor.py --session E300: image distance and model separation on a grid of the two session offsets at
#      the prior state (streak fraction 0, energy scale 1), then its reading per run.
#   bash scripts/stageG_e300_offset_map.sh 0 > results/stageG/logs/e300_offset_map.log 2>&1
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
C="--sessions E300 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --iters 3 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 3 2 --e300-bc14-peg --base E300 distgen:total_charge:value 1637"
. scripts/stageG_efb_chain_lib.sh
carrier() {
  local TAG=$1; shift
  [ -f results/stageE/fits/$TAG.json ] && { log "$TAG exists"; return 0; }
  $PY scripts/run_stageE_fit.py $C "$@" --tag $TAG > $L/fit_$TAG.log 2>&1
  [ -f results/stageE/fits/$TAG.json ] && log "$TAG written" || { log "$TAG failed (see $L/fit_$TAG.log)"; return 1; }
}
map() {
  local NAME=$1 TAG=$2
  [ -f results/stageG/anchor/$NAME.json ] || $PY scripts/stageG_efb_anchor.py scan --tag $NAME --fit results/stageE/fits/$TAG.json \
    --session E300 --centres prior --streak zero --neutral-screen --l1 -1.5 -0.5 0.5 1.5 2.5 --l2 -6 6 1 > $L/anchor_$NAME.log 2>&1
  $PY scripts/stageG_efb_anchor.py read --tag $NAME > $L/anchor_${NAME}_read.log 2>&1 && log "$NAME read" || log "$NAME failed (see $L/anchor_$NAME.log)"
}
carrier carrier_E300_default && map e300_default carrier_E300_default
carrier carrier_E300_pulses --pulse-lengths E300 1.56 2.15 && map e300_pulses carrier_E300_pulses
carrier carrier_E300_pulses_f065 --pulse-lengths E300 1.56 2.15 --base E300 drive_fraction 0.65 && map e300_pulses_f065 carrier_E300_pulses_f065
log "E300 offset maps ended"
