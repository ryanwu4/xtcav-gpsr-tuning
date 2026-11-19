#!/bin/bash
# Identified-directions fit of the fit with every machine input limited to 2 sigma (Ryan 11-19; E331_H_long_limits,
# scripts/stageG_efb_fit_limits.sh, docs/stageG_log.md 11-18 22:16, 23:38), by the procedure of
# scripts/stageG_efb_fits_under_sub.sh:
#   1. sensitivity at that fit's prior state    E331_H_long_limits_prior   (scripts/stageG_e331_jacobian.py; as before)
#   2. sensitivity at its fitted state          E331_H_long_limits_fitted  (to see whether the directions depend on
#                                                                           where they are taken)
#   3. identified-directions fit                E331_H_long_limits_sub05   (set-up of the limited fit; 5 % cut of 1.,
#                                                                           weight 30)
#   4. Bmad probe of 3.'s fitted state          data/s2e_efb_probe_E331_limits_sub05 (56 workers, in the background)
#   5. only if results/stageG/identifiability/RUN_FITTED_DIRECTIONS exists when 3. ends: the same fit with the
#      directions of 2. (E331_H_long_limits_sub05f) and its Bmad probe data/s2e_efb_probe_E331_limits_sub05f (after 4.)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1119a bash scripts/stageG_efb_fits_limits_sub.sh 0 \
#     > results/stageG/logs/efb_fits_limits_sub.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
ID=results/stageG/identifiability
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --init-state results/stageE/fits/E331_H_long_under_delay_start.json"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit() {   # tag, then further options
  TAG=$1; shift
  done_fit $TAG && { log "$TAG already done"; return 0; }
  log "$TAG started"
  $PY scripts/run_stageE_fit.py $C "$@" --tag $TAG > $L/fit_$TAG.log 2>&1
  done_fit $TAG || { log "$TAG stopped without a result (see $L/fit_$TAG.log)"; return 1; }
  log "$TAG done: $(grep "restart 0: img" $L/fit_$TAG.log | cut -c1-120)"
}
probe() {   # probe name, fit tag: Bmad rows of the fitted state (56 workers), then scored against the measured images
  NAME=$1; TAG=$2
  [ -f data/$NAME/score.json ] && { log "$NAME already scored"; return 0; }
  until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one 56-worker probe at a time
  if [ ! -f data/$NAME/manifest.json ]; then
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 \
      --point fit results/stageE/fits/$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; return 1; }
  fi
  log "$NAME tracking started"
  systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
  log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
  $PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
  [ -f data/$NAME/score.json ] && log "$NAME scored" || log "$NAME not scored (see $L/probe_${NAME}_score.log)"
}
sens() {   # state (reset | fitted), tag
  [ -f $ID/subspace_$2_cut0.05.json ] && { log "sensitivity $2 already done"; return 0; }
  log "sensitivity $2 started"
  $PY scripts/stageG_e331_jacobian.py --fit results/stageE/fits/E331_H_long_limits.json --state $1 --tag $2 > $L/jacobian_$2.log 2>&1
  [ -f $ID/subspace_$2_cut0.05.json ] || { log "sensitivity $2 stopped without a result (see $L/jacobian_$2.log)"; return 1; }
  log "sensitivity $2 done: $(grep "cut 0.05: k" $L/jacobian_$2.log | head -1 | cut -c1-200)"
}
sens reset E331_H_long_limits_prior || { log "chain stopped"; exit 1; }
sens fitted E331_H_long_limits_fitted
fit E331_H_long_limits_sub05 --subspace $ID/subspace_E331_H_long_limits_prior_cut0.05.json 30 && { probe s2e_efb_probe_E331_limits_sub05 E331_H_long_limits_sub05 & }
if [ -f $ID/RUN_FITTED_DIRECTIONS ] && [ -f $ID/subspace_E331_H_long_limits_fitted_cut0.05.json ]; then
  fit E331_H_long_limits_sub05f --subspace $ID/subspace_E331_H_long_limits_fitted_cut0.05.json 30 && { wait; probe s2e_efb_probe_E331_limits_sub05f E331_H_long_limits_sub05f; }
else
  log "fit with the fitted-state directions not requested"
fi
wait
log "chain ended"
