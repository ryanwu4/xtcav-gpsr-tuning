#!/bin/bash
# E331 fits with the energy-feedback-frame surrogate (bundle c_h_long_ema), the 11-18 priors (movers 0, L0B -13 deg,
# scan gain N(1, 0.3), BC14 / BC20 setpoints 4.5 / 10 MeV, hard limits at 2 sigma; scripts/stageG_efb_fits_newpriors.sh)
# and the FF correctors centred on 0 (sigma 0.015 kG.m, limited at 2 sigma): at their supply readbacks the two vertical
# ones put 92 mm of dispersion on the model's screen against the calibrated 59 mm (docs/stageG_log.md 11-18 01:1x).
# Session-offset centres from the anchor scan repeated with the correctors at 0 (results/stageG/anchor/
# box_centres_corr0.txt): the image distance has its minimum at L1 offset -3.3 deg, where the images want L2 +0.1 and
# the separation +0.7 deg.
#   1. full fit                        E331_H_long_corr0          L1 N(-3.5, 2), L2 N(+0.5, 2)
#   2. Bmad probe of its fitted state  data/s2e_efb_probe_E331_corr0 (237 window steps, CPU, in the background)
#   3. sensitivity at its prior state  E331_H_long_corr0_prior    (scripts/stageG_e331_jacobian.py)
#   4. identified-directions fit       E331_H_long_corr0_sub05    (5 % cut of 3., weight 30)
#   5. Bmad probe of 4.'s fitted state data/s2e_efb_probe_E331_corr0_sub05
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1118b bash scripts/stageG_efb_fits_corr0.sh 0 \
#     > results/stageG/logs/efb_fits_corr0.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 -3.5 2 --l2-session E331 0.5 2"
FULL=E331_H_long_corr0
SUBFIT=E331_H_long_corr0_sub05
SUB=results/stageG/identifiability/subspace_${FULL}_prior_cut0.05.json
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit() {   # tag, then further options
  TAG=$1; shift
  done_fit $TAG && { log "$TAG already done"; return 0; }
  log "$TAG started"
  $PY scripts/run_stageE_fit.py $C "$@" --tag $TAG > $L/fit_$TAG.log 2>&1
  done_fit $TAG || { log "$TAG failed (see $L/fit_$TAG.log)"; return 1; }
  log "$TAG done: $(grep "restart 0: img" $L/fit_$TAG.log | cut -c1-120)"
}
probe() {   # probe name, fit tag: Bmad rows of the fitted state (56 workers), then scored against the measured images
  NAME=$1; TAG=$2
  [ -f data/$NAME/score.json ] && { log "$NAME already scored"; return 0; }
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
fit $FULL || exit 1
probe s2e_efb_probe_E331_corr0 $FULL &
if [ ! -f $SUB ]; then
  log "sensitivity at the prior state started"
  $PY scripts/stageG_e331_jacobian.py --fit results/stageE/fits/$FULL.json --tag ${FULL}_prior > $L/jacobian_${FULL}_prior.log 2>&1
  [ -f $SUB ] || { log "sensitivity failed (see $L/jacobian_${FULL}_prior.log)"; wait; exit 1; }
  log "sensitivity done: $(grep "cut 0.05: k" $L/jacobian_${FULL}_prior.log | head -1 | cut -c1-200)"
fi
fit $SUBFIT --subspace $SUB 30 || { wait; exit 1; }
wait
probe s2e_efb_probe_E331_corr0_sub05 $SUBFIT
log "chain done"
