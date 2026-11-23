#!/bin/bash
# Tracked check of the charge-share finding (log 11-23 10:30): the E300 full fit (E300_H_long_e331conv) with one input
# changed, the drive fraction 0.720 -> 0.658, so that the simulation's drive charge share is the 0.72 the fit's model
# renders (the simulation makes 0.775 of the fitted input at the fitted pulse lengths). Re-weighting Bmad's beams to
# 0.72 brought Bmad from 0.742 to 0.544 against the measured images; this probe has the wakes and the compression of
# the changed split as well. All 48 fitted steps, about 1 h; starts when no other tracking campaign runs.
# Not a fit: the surrogate columns of its score are at the changed input and mean nothing; read Bmad against measured.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-e300-share-probe bash scripts/stageG_e300_share_probe.sh \
#     > results/stageG/logs/e300_share_probe.log 2>&1 < /dev/null &
set -u
GPU=0
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
F=results/stageE/fits
BASE=E300_H_long_e331conv
NAME=s2e_efb_probe_E300_share072
[ -f data/$NAME/score.json ] && { log "$NAME already scored"; exit 0; }
[ -f $F/${BASE}_set_share072.json ] || CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_set_input.py $F/$BASE.json --tag share072 --drive-share 0.7203 \
  >> $L/e300_set_input.log 2>&1 || { log "set-input file not written (see $L/e300_set_input.log)"; exit 1; }
until grep -q "s2e_efb_probe_E300_swap_inputs tracking:" $L/e300_swap_probe.log; do sleep 60; done
until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one tracking campaign at a time
if [ ! -f data/$NAME/manifest.json ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 --point fit $F/${BASE}_set_share072.json fitted \
    > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; exit 1; }
fi
log "$NAME tracking started"
systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
$PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
[ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; exit 1; }
