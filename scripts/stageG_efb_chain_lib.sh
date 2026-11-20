# Shared steps of the Stage G energy-feedback fit chains (source it after cd to the repo; set GPU and C first).
#   fit TAG [options]        run_stageE_fit.py $C [options] --tag TAG                     -> results/stageE/fits/TAG.json
#   probe NAME TAG           Bmad rows of TAG's fitted state (56 workers), then scored     -> data/NAME/score.json
#   sens FIT STATE TAG       stageG_e331_jacobian.py at FIT's state (reset | fitted)       -> $ID/subspace_TAG_cut0.05.json
#   start FIT SUBTAG OUT     FIT with its inputs projected onto the directions of SUBTAG   -> OUT (an --init-state file)
# Each step skips itself when its result exists and returns 1 when it leaves none. Do not edit while a chain runs.
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=results/stageG/logs
ID=results/stageG/identifiability
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit() {
  local TAG=$1; shift
  done_fit $TAG && { log "$TAG already done"; return 0; }
  log "$TAG started"
  $PY scripts/run_stageE_fit.py $C "$@" --tag $TAG > $L/fit_$TAG.log 2>&1
  done_fit $TAG || { log "$TAG stopped without a result (see $L/fit_$TAG.log)"; return 1; }
  log "$TAG done: $(grep "restart 0: img" $L/fit_$TAG.log | cut -c1-120)"
}
probe() {
  local NAME=$1 TAG=$2
  [ -f data/$NAME/score.json ] && { log "$NAME already scored"; return 0; }
  until ! pgrep -u rwu4 -f "[i]njector_campaign " > /dev/null; do sleep 30; done      # one tracking campaign at a time
  if [ ! -f data/$NAME/manifest.json ]; then
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 \
      --point fit results/stageE/fits/$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; return 1; }
  fi
  log "$NAME tracking started"
  systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
  log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
  $PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
  [ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; return 1; }
}
sens() {
  local FIT=$1 STATE=$2 TAG=$3
  [ -f $ID/subspace_${TAG}_cut0.05.json ] && { log "sensitivity $TAG already done"; return 0; }
  log "sensitivity $TAG started"
  $PY scripts/stageG_e331_jacobian.py --fit results/stageE/fits/$FIT.json --state $STATE --tag $TAG > $L/jacobian_$TAG.log 2>&1
  [ -f $ID/subspace_${TAG}_cut0.05.json ] || { log "sensitivity $TAG stopped without a result (see $L/jacobian_$TAG.log)"; return 1; }
  log "sensitivity $TAG done: $(grep "cut 0.05: k" $L/jacobian_$TAG.log | head -1 | cut -c1-200)"
}
start() {
  local FIT=$1 SUBTAG=$2 OUT=$3
  [ -f $OUT ] && { log "start state $OUT already there"; return 0; }
  $PY scripts/stageG_efb_projected_start.py --fit results/stageE/fits/$FIT.json \
    --subspace $ID/subspace_${SUBTAG}_cut0.05.json --out $OUT > $L/projected_start_$FIT.log 2>&1
  [ -f $OUT ] || { log "start state stopped without a result (see $L/projected_start_$FIT.log)"; return 1; }
  log "start state done: $(grep "inputs projected" $L/projected_start_$FIT.log | cut -c1-120)"
}
