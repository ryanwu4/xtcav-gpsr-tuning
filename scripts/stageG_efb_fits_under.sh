#!/bin/bash
# E331 fit started on the other side of the witness's full compression (docs/stageG_log.md 11-18 05:10 and 05:45).
# As the corrector-zero fit (scripts/stageG_efb_fits_corr0.sh: energy-feedback-frame surrogate c_h_long_ema, movers 0,
# L0B -13 deg, scan gain N(1, 0.3), setpoints 4.5 / 10 MeV, hard limits at 2 sigma, FF correctors centred on 0), but
#   L1 session offset   N(+0.5, 1) deg, limited to -1.5 .. +2.5: the DAQ anchor, where the elog's BC11 scans and the
#                       measured witness lengths put it (the two earlier fits sat at -2.5 / -2.9, where the model's
#                       witness is over-compressed and does not shrink along the scan as the measured one does)
#   L2 session offset   N(+3, 2) deg
#   cathode delays      matched to the injector TCAV (8.16 / 7.41 / 8.91 ps, prior width 0.3 ps) instead of the logbook
#                       labels 8.8 / 7.9 / 10.3 ps with width 0.1 ps (run_stageE_fit.py --e331-delay-tcav0)
#   start               per-run L2 offsets and gains from the bunch-length map (stageG_efb_move_state.py ->
#                       results/stageE/fits/E331_H_long_under_delay_start.json); machine inputs at their priors
#   1. full fit                        E331_H_long_under
#   2. Bmad probe of its fitted state  data/s2e_efb_probe_E331_under (237 window steps, 56 workers), then scored
# Rerunning skips finished steps.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-fits-1118c bash scripts/stageG_efb_fits_under.sh 0 \
#     > results/stageG/logs/efb_fits_under.log 2>&1 < /dev/null &
set -u
GPU=${1:-0}
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
C="--sessions E331 --variant A --model cnf_h_long_boxcentre --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.3 --hard-sigma E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --init-state results/stageE/fits/E331_H_long_under_delay_start.json"
FULL=E331_H_long_under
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
probe s2e_efb_probe_E331_under $FULL
log "chain done"
