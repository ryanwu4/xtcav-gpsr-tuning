#!/bin/bash
# After the fit on the under-compressed side of the witness (scripts/stageG_efb_fits_under.sh: E331_H_long_under,
# image loss 0.2522, docs/stageG_log.md 11-18 08:05), the sensitivity analysis and identified-directions fit in its
# set-up (same priors, cathode delays and start state), then the identified-directions fit of the corrector-zero state
# that scripts/stageG_efb_fits_corr0.sh was stopped before (its sensitivity run is done):
#   1. sensitivity at the new fit's prior state   E331_H_long_under_prior   (scripts/stageG_e331_jacobian.py)
#   2. identified-directions fit                  E331_H_long_under_sub05   (5 % cut of 1., weight 30)
#   3. Bmad probe of 2.'s fitted state            data/s2e_efb_probe_E331_under_sub05 (56 workers, in the background)
#   4. identified-directions fit, corrector-zero  E331_H_long_corr0_sub05   (5 % cut of E331_H_long_corr0_prior, weight 30)
#   5. Bmad probe of 4.'s fitted state            data/s2e_efb_probe_E331_corr0_sub05 (after 3.)
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1118d bash scripts/stageG_efb_fits_under_sub.sh 0 \
#     > results/stageG/logs/efb_fits_under_sub.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
C0="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2 --ff-correctors-zero E331 0.015"
CU="$C0 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --init-state results/stageE/fits/E331_H_long_under_delay_start.json"
CC="$C0 --l1-session E331 -3.5 2 --l2-session E331 0.5 2"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit() {   # tag, common options, then further options
  TAG=$1; shift
  done_fit $TAG && { log "$TAG already done"; return 0; }
  log "$TAG started"
  $PY scripts/run_stageE_fit.py "$@" --tag $TAG > $L/fit_$TAG.log 2>&1
  done_fit $TAG || { log "$TAG failed (see $L/fit_$TAG.log)"; return 1; }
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
  [ -f data/$NAME/score.json ] && log "$NAME scored" || log "$NAME scoring failed (see $L/probe_${NAME}_score.log)"
}
SUBU=results/stageG/identifiability/subspace_E331_H_long_under_prior_cut0.05.json
SUBC=results/stageG/identifiability/subspace_E331_H_long_corr0_prior_cut0.05.json
if [ ! -f $SUBU ]; then
  log "sensitivity at the new fit's prior state started"
  $PY scripts/stageG_e331_jacobian.py --fit results/stageE/fits/E331_H_long_under.json --tag E331_H_long_under_prior > $L/jacobian_E331_H_long_under_prior.log 2>&1
  [ -f $SUBU ] || { log "sensitivity failed (see $L/jacobian_E331_H_long_under_prior.log)"; exit 1; }
  log "sensitivity done: $(grep "cut 0.05: k" $L/jacobian_E331_H_long_under_prior.log | head -1 | cut -c1-200)"
fi
fit E331_H_long_under_sub05 $CU --subspace $SUBU 30 && { probe s2e_efb_probe_E331_under_sub05 E331_H_long_under_sub05 & }
fit E331_H_long_corr0_sub05 $CC --subspace $SUBC 30 && { wait; probe s2e_efb_probe_E331_corr0_sub05 E331_H_long_corr0_sub05; }
wait
log "chain done"
