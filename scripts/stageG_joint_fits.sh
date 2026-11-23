#!/bin/bash
# Joint E300 + E331 fits on the energy-frame surrogate (Ryan 11-22: "continue on joint fits"; separate machine states
# first, then "how binding machine states together between the two runs degrades performance, if it does at all").
# Each session keeps its own signed-off set-up: E300 as in scripts/stageG_e300_fits.sh, E331 as in the standing fit
# (scripts/stageG_efb_fits_psdl_gain.sh). Full fits, one start each; compare with the two single-session full fits.
#   1. separate   variant B: every machine input per session, only the image blur shared. Start: each session's own
#                 full fit (E300_H_long_e331conv, E331_H_long_limits_psdl1_gain088).
#   2. bound      variant A: one value for both days of the sextupole strengths, launch quads, sextupole movers, gun
#                 phase and field, L0B, L0AF phase, laser spot / truncation / MTE / timing and the BC14 / BC20 setpoint
#                 offsets. Per session: charge, delay, pulse lengths (the variant's own session inputs), drive fraction and
#                 solenoid (--session-knobs), and everything that is not a machine input (L1 / L2 offsets, shifts, gains,
#                 streak, energy scale, FF settings). E331 takes E300's widths on the sextupoles and launch quads (the
#                 04-15 readbacks +- 1 %), so that the bound values are the same in both models.
#                 Start: bound inputs at their centres, the rest from each session's own full fit (stageG_joint_start.py).
#   3. bound_sext as 2 with the six sextupole strengths per session (E331 at its own +- 300 / 115 / 150 kG), to split the
#                 cost of binding into the sextupoles and the rest.
# The bound definitions are the assistant's, stated to Ryan on 11-22 23:40; results provisional until he agrees.
# After each fit: each session's half as a single-session file (stageG_extract_session.py) and its Bmad probe (E300 half of
# all three; E331 half of the two bound fits; the separate fit's E331 half starts at the already probed standing full fit).
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-joint-fits bash scripts/stageG_joint_fits.sh 0 \
#     > results/stageG/logs/joint_fits.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
E300="--veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
E331="--veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
C="--sessions E300 E331 --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 $E300 $E331"
. scripts/stageG_efb_chain_lib.sh
F=results/stageE/fits
F300=E300_H_long_e331conv
F331=E331_H_long_limits_psdl1_gain088
OWN="drive_fraction SOL10111:solenoid_field_scale"
SEXT="S1ELkG S2ELkG S3ELkG S1ER_dkG S2ER_dkG S3ER_dkG"
QW="--sigma E331 Q19851kG 0.64 --sigma E331 Q19871kG 0.42"
SW="--sigma E331 S1ELkG 14 --sigma E331 S2ELkG 32 --sigma E331 S3ELkG 11.5 --sigma E331 S1ER_dkG 14 --sigma E331 S2ER_dkG 32 --sigma E331 S3ER_dkG 11.5"
half() {       # half SESSION JOINT_TAG PROBE_NAME: the session's half of a joint fit and its Bmad probe
  local SES=$1 TAG=$2 NAME=$3
  [ -f $F/${SES}_from_$TAG.json ] || $PY scripts/stageG_extract_session.py $F/$TAG.json --session $SES > $L/extract_${SES}_$TAG.log 2>&1 \
    || { log "$SES half of $TAG not extracted (see $L/extract_${SES}_$TAG.log)"; return 1; }
  probe $NAME ${SES}_from_$TAG
}
if [ "${2:-}" = "check" ]; then          # three-iteration code-path checks of the three set-ups (not fits)
  for V in "separate --variant B" "bound --variant A --session-knobs $OWN $QW $SW" "bound_sext --variant A --session-knobs $OWN $SEXT $QW"; do
    set -- $V; T=smoke_E300+E331_H_long_$1; shift
    [ -f $F/$T.json ] || $PY scripts/run_stageE_fit.py $C "$@" --iters 3 --tag $T > $L/fit_$T.log 2>&1 || { log "$T failed (see $L/fit_$T.log)"; exit 1; }
    log "$T: $(grep "restart 0: img" $L/fit_$T.log | cut -c1-120)"
  done
  exit 0
fi
[ -f $F/${F300}_start_bound.json ] && [ -f $F/${F331}_start_bound.json ] \
  || $PY scripts/stageG_joint_start.py $F/$F300.json $F/$F331.json --tag bound > $L/joint_start_bound.log 2>&1 \
  || { log "start states not written (see $L/joint_start_bound.log)"; exit 1; }
START="--init-state $F/${F300}_start_bound.json $F/${F331}_start_bound.json"
fit E300+E331_H_long_separate --variant B --init-state $F/$F300.json $F/$F331.json || { log "chain stopped"; exit 1; }
( half E300 E300+E331_H_long_separate s2e_efb_probe_E300_joint_separate ) &
fit E300+E331_H_long_bound --variant A --session-knobs $OWN $QW $SW $START || { wait; log "chain stopped"; exit 1; }
( half E300 E300+E331_H_long_bound s2e_efb_probe_E300_joint_bound; half E331 E300+E331_H_long_bound s2e_efb_probe_E331_joint_bound ) &
fit E300+E331_H_long_bound_sext --variant A --session-knobs $OWN $SEXT $QW $START || { wait; log "chain stopped"; exit 1; }
wait
half E300 E300+E331_H_long_bound_sext s2e_efb_probe_E300_joint_bound_sext
half E331 E300+E331_H_long_bound_sext s2e_efb_probe_E331_joint_bound_sext
log "chain ended"
