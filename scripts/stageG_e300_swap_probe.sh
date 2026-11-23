#!/bin/bash
# Which E300 input does Bmad respond to where the surrogate does not? Two E300 states fitted on from the full fit
# (the reduced fit, and the E300 half of the joint fit with separate machine states) have the same surrogate images as
# the full fit and are worse in Bmad (0.894 and 0.824 against 0.742). One Bmad probe of the full fit
# (E300_H_long_e331conv) with groups of machine inputs set to the reduced fit's values; everything that is not a machine
# input (per-run settings, session offsets, streak, blur) stays the full fit's:
#   all         every machine input (do the inputs carry the difference at all?)
#   l0af        L0AF phase                     +1.50 -> +0.32 sigma
#   sol         solenoid                       -0.15 -> +0.65
#   wit         witness pulse length           -0.65 -> -1.34
#   l0b_timing  L0B phase, laser timing        +1.58 -> +0.42, +1.60 -> +1.09
#   rest        the other inputs that moved by 0.4 sigma or more (laser truncation radius, BC14 / BC20 setpoint offsets,
#               Q4FF, Q3FF, S2ER vertical offset)
# Every second fitted step (24 of 48 per point, 144 rows, about 1.6 h), compared row by row with the full fit's probe
# (s2e_efb_probe_E300_e331conv; same random numbers per step). Starts when the joint chain has ended.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e300-swap-probe bash scripts/stageG_e300_swap_probe.sh \
#     > results/stageG/logs/e300_swap_probe.log 2>&1 < /dev/null &
set -u
GPU=0
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
F=results/stageE/fits
BASE=E300_H_long_e331conv
DONOR=E300_H_long_e331conv_sub05f_from_fit
NAME=s2e_efb_probe_E300_swap_inputs
[ -f data/$NAME/score.json ] && { log "$NAME already scored"; exit 0; }
swap() {
  local T=$1; shift
  [ -f $F/${BASE}_swap_$T.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_swap_inputs.py $F/$BASE.json $F/$DONOR.json --tag $T --inputs "$@" \
    >> $L/e300_swap_inputs.log 2>&1 || { log "swap $T failed (see $L/e300_swap_inputs.log)"; exit 1; }
}
swap all all
swap l0af L0AF_phase_offset_deg
swap sol SOL10111:solenoid_field_scale
swap wit distgen:t_dist:dists:d1:sigma_t:value
swap l0b_timing L0BPhaseSet laser_timing_ps
swap rest distgen:r_dist:truncation_radius:value BC14EnergyOffset BC20EnergyOffset ff:Q4FFkG ff:Q3FFkG S2ER_yOffset
log "swap files written"
[ "${1:-}" = "files" ] && exit 0
until grep -q "chain ended\|chain stopped" $L/joint_fits.log; do sleep 60; done
until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one tracking campaign at a time
if [ ! -f data/$NAME/manifest.json ]; then
  P=""; for T in all l0af sol wit l0b_timing rest; do P="$P --point $T $F/${BASE}_swap_$T.json fitted"; done
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 --every 2 $P \
    > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; exit 1; }
fi
log "$NAME tracking started"
systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
$PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
[ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; exit 1; }
