#!/bin/bash
# Identified-directions fit started inside the directions at the fit with every machine input limited (11-19;
# docs/stageG_log.md 11-19 14:3x). The two fits of scripts/stageG_efb_fits_limits_sub.sh start from the common start
# state and end near the prior centres (image loss 0.298 / 0.299); the limited fit's own inputs projected onto its
# fitted-state directions give 0.2815 with no refit, so those fits did not reach the best point inside the directions.
#   1. start state: E331_H_long_limits with its input pulls projected onto its fitted-state directions (5 % cut),
#      nuisances as fitted                       results/stageE/fits/E331_H_long_limits_projected_fitted_start.json
#   2. identified-directions fit from there      E331_H_long_limits_sub05f_from_fit (same options, same directions,
#                                                                                    weight 30)
#   3. Bmad probe of 2.'s fitted state           data/s2e_efb_probe_E331_limits_sub05f_from_fit (56 workers, after any
#                                                                                    probe still tracking)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1119b bash scripts/stageG_efb_fit_limits_sub_from_fit.sh 0 \
#     > results/stageG/logs/efb_fit_limits_sub_from_fit.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
ID=results/stageG/identifiability
START=results/stageE/fits/E331_H_long_limits_projected_fitted_start.json
TAG=E331_H_long_limits_sub05f_from_fit
NAME=s2e_efb_probe_E331_limits_sub05f_from_fit
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }

if [ ! -f $START ]; then
  log "start state started"
  $PY scripts/stageG_efb_projected_start.py --fit results/stageE/fits/E331_H_long_limits.json \
    --subspace $ID/subspace_E331_H_long_limits_fitted_cut0.05.json --out $START > $L/projected_start.log 2>&1
  [ -f $START ] || { log "start state stopped without a result (see $L/projected_start.log); chain stopped"; exit 1; }
  log "start state done: $(grep "inputs projected" $L/projected_start.log | cut -c1-120)"
fi
if ! done_fit $TAG; then
  log "$TAG started"
  $PY scripts/run_stageE_fit.py $C --init-state $START --subspace $ID/subspace_E331_H_long_limits_fitted_cut0.05.json 30 --tag $TAG > $L/fit_$TAG.log 2>&1
  done_fit $TAG || { log "$TAG stopped without a result (see $L/fit_$TAG.log); chain stopped"; exit 1; }
  log "$TAG done: $(grep "restart 0: img" $L/fit_$TAG.log | cut -c1-120)"
fi
if [ ! -f data/$NAME/score.json ]; then
  until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one 56-worker probe at a time
  if [ ! -f data/$NAME/manifest.json ]; then
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 \
      --point fit results/stageE/fits/$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log); chain stopped"; exit 1; }
  fi
  log "$NAME tracking started"
  systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
  log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
  $PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
  [ -f data/$NAME/score.json ] && log "$NAME scored" || log "$NAME not scored (see $L/probe_${NAME}_score.log)"
fi
log "chain ended"
