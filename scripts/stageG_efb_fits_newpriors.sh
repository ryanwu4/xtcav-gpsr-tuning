#!/bin/bash
# E331 full fits with the energy-feedback-frame surrogate (twice-the-steps model, bundle c_h_long_ema) and the priors
# re-derived for that frame (Ryan 11-18: "start with new centers, then 2 sigma binding ... bc14 narrow is ok"):
#   prior centres   sextupole movers 0, L0B -13 deg (model cnf_h_long_boxcentre, configs/fit_stageH_long_boxcentre_15673.yaml)
#   scan gain       N(1, 0.3)
#   setpoints       BC14 / BC20 energy-feedback targets N(0, 4.5 MeV) / N(0, 10 MeV) (run_stageE_fit.EFB_SIGMA)
#   hard limits     2 sigma on the scan gains (0.4 .. 1.6), the L1 / L2 session offsets (+-4 deg about the centre) and
#                   the two setpoints (+-9 / +-20 MeV); the streak as before (sigma 10 %, limit +-10 %)
# Two session-offset centres, both on the line where the model's separation matches the measured one at gain 1
# (scripts/stageG_efb_anchor.py, docs/stageG_log.md 11-17 23:42 and 11-18 00:24), one after the other on one GPU:
#   E331_H_long_newpriors_L1m3     L1 N(-3, 2), L2 N(+1, 2)     (my recommendation: the separation curves fit best and the
#                                                                gain they want is ~1 at L1 -3.5 .. -4.5)
#   E331_H_long_newpriors_L1m1p5   L1 N(-1.5, 2), L2 N(+2, 2)   (the old-frame L1 centre)
# Rerunning skips finished fits.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1118 bash scripts/stageG_efb_fits_newpriors.sh 0 \
#     > results/stageG/logs/efb_fits_newpriors.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2"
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
fit E331_H_long_newpriors_L1m3 --l1-session E331 -3 2 --l2-session E331 1 2
fit E331_H_long_newpriors_L1m1p5 --l1-session E331 -1.5 2 --l2-session E331 2 2
log "chain done"
