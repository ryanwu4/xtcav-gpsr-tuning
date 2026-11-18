#!/bin/bash
# First E331 fits with an energy-feedback-frame surrogate (Ryan 11-17: "start with both fits"): the model with
# twice the steps (bundle c_h_long_ema, fit model cnf_h_long, configs/fit_stageH_long_15673.yaml), the old-frame
# fits' set-up otherwise (single session E331, streak bounded to +-10 %, session priors L2 N(6, 2) / L1 N(-1.5, 2)).
#   1. full fit                       E331_H_long_vb10   (as E331_G_scratch_vb10)
#   2. sensitivity at the prior state E331_H_long_prior  (scripts/stageG_e331_jacobian.py on fit 1: input pulls and
#                                     per-run settings zeroed; session offsets, streak, energy scale, blur from fit 1)
#   3. identified-directions fit      E331_H_long_sub05  (5 % cut of 2., weight 30; as E331_G_scratch_sub05)
# 2. needs fit 1's session offsets, so the three run one after the other on one GPU. Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1117 bash scripts/stageG_efb_fits_chain.sh 0 \
#     > results/stageG/logs/efb_fits_chain.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
C="--sessions E331 --variant A --model cnf_h_long --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
SUB=results/stageG/identifiability/subspace_E331_H_long_prior_cut0.05.json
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
fit E331_H_long_vb10 || exit 1
if [ ! -f $SUB ]; then
  log "sensitivity at the prior state started"
  $PY scripts/stageG_e331_jacobian.py --fit results/stageE/fits/E331_H_long_vb10.json --tag E331_H_long_prior > $L/jacobian_E331_H_long_prior.log 2>&1
  [ -f $SUB ] || { log "sensitivity failed (see $L/jacobian_E331_H_long_prior.log)"; exit 1; }
  log "sensitivity done: $(grep "cut 0.05: k" $L/jacobian_E331_H_long_prior.log | head -1 | cut -c1-200)"
fi
fit E331_H_long_sub05 --subspace $SUB 30 || exit 1
log "chain done"
