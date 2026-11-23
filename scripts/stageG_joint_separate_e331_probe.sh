#!/bin/bash
# Bmad check of the E331 half of the joint fit with separate machine states (E300+E331_H_long_separate). The joint chain
# (stageG_joint_fits.sh) does not probe that half: it was expected to stay at the standing E331 full fit, but the further
# 114 min of fitting moved it (fitted-step image distance 0.654 -> 0.611, more inputs near their 2 sigma limits). Every
# third fitted step (79 of 237 rows, about 1 h) in the gap while the chain's bound fit is on the GPU and nothing is
# tracked; compare row by row with the standing fit's probe (s2e_efb_probe_E331_limits_psdl1_gain088).
# Steps as probe() of stageG_efb_chain_lib.sh, with --every 3. Waits for the chain's E300 half first.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-joint-separate-e331-probe \
#     bash scripts/stageG_joint_separate_e331_probe.sh > results/stageG/logs/joint_separate_e331_probe.log 2>&1 < /dev/null &
set -u
GPU=0
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
F=results/stageE/fits
TAG=E300+E331_H_long_separate
NAME=s2e_efb_probe_E331_joint_separate_every3
[ -f data/$NAME/score.json ] && { log "$NAME already scored"; exit 0; }
[ -f $F/E331_from_$TAG.json ] || $PY scripts/stageG_extract_session.py $F/$TAG.json --session E331 > $L/extract_E331_$TAG.log 2>&1 \
  || { log "E331 half of $TAG not extracted (see $L/extract_E331_$TAG.log)"; exit 1; }
log "E331 half of $TAG extracted"
until grep -q "s2e_efb_probe_E300_joint_separate \(scored\|not scored\|already scored\)\|s2e_efb_probe_E300_joint_separate: probe not built" $L/joint_fits.log; do sleep 30; done
until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one tracking campaign at a time
if [ ! -f data/$NAME/manifest.json ]; then
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 --every 3 \
    --point fit $F/E331_from_$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; exit 1; }
fi
log "$NAME tracking started"
systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
$PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
[ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; exit 1; }
