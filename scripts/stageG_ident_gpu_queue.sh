#!/bin/bash
# Stage G identifiability study (Ryan 11-08 ~22:50): GPU 0 queue. GPU 1 is reserved for Ryan; the CPU side
# (stageG_ident_cpu_queue.sh) uses <= 64 cores. Order (Ryan): recovery tests first.
#   0. known-answer targets A: Bmad images at the BC20 fit's fitted state (data/s2e_probe_E331_gb)
#   1. sensitivity (Jacobian SVD) of the E331 images at the prior state, from-scratch MFFF model
#   2. recovery A, full fit                      (fit the Bmad-made images, compare with the known inputs)
#   3. real data, identified directions only     (-> Bmad check on the CPU queue)
#   4. recovery A, identified directions only
#   5. recovery B (random 1-sigma state, built by the CPU queue): full, identified directions
#   6. real data, all but the injector / all but injector + sextupoles (-> Bmad checks)
#   7. recovery A, the two hand subsets;  8. recovery B, the two hand subsets
# Every fit: the from-scratch MFFF model's streak-bounded E331 setup (E331_G_scratch_vb10), per-run freedoms free.
#   setsid nohup scripts/stageG_ident_gpu_queue.sh >> results/stageG/logs/ident_gpu_queue.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
C="--sessions E331 --variant A --model cnf_g_scratch --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
SUB=results/stageG/identifiability/subspace_E331_scratch_prior_cut0.05.json
W=30
INJ="laser_timing_ps GUNF:rf_field_scale GUNF:theta0_deg distgen:t_dist:dists:d2:avg_t:value drive_fraction distgen:total_charge:value L0AF_phase_offset_deg SOL10111:solenoid_field_scale distgen:r_dist:sigma_xy:value distgen:r_dist:truncation_radius:value distgen:start:MTE:value distgen:t_dist:dists:d1:sigma_t:value distgen:t_dist:dists:d2:sigma_t:value"
SEXT="S1ELkG S2ELkG S3ELkG S1ER_dkG S2ER_dkG S3ER_dkG"
TA=results/stageG/truth/gb
TB=results/stageG/truth/tB
L=results/stageG/logs
mkdir -p $L
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
done_fit() { [ -f results/stageE/fits/$1.json ] && grep -q '"score_full"' results/stageE/fits/$1.json; }
fit() {
  local tag=$1; shift
  if done_fit $tag; then log "$tag exists, skipped"; return; fi
  log "$tag start"
  $PY scripts/run_stageE_fit.py $C "$@" --tag $tag > $L/$tag.log 2>&1
  log "$tag exit $?: $(grep 'restart 0' $L/$tag.log)"
}
rec() {
  done_fit $1 && $PY scripts/stageG_recovery_score.py results/stageE/fits/$1.json $2 $([ -f $SUB ] && echo --subspace $SUB) 2>&1 | tail -1
}
log "GPU queue started (pid $$)"
[ -f $TA/truth.json ] || $PY scripts/stageG_truth_targets.py s2e_probe_E331_gb gb --out $TA 2>&1 | tail -1
[ -f results/stageG/identifiability/E331_scratch_prior.json ] || {
  log "sensitivity start"
  $PY scripts/stageG_e331_jacobian.py > $L/jacobian.log 2>&1
  log "sensitivity exit $?"; grep -E "^(marginal|plain)|cut " $L/jacobian.log; }
fit E331_R_gb_full --e331-targets $TA; rec E331_R_gb_full $TA
if [ -f $SUB ]; then
  fit E331_G_scratch_sub05 --subspace $SUB $W
  fit E331_R_gb_sub05 --e331-targets $TA --subspace $SUB $W; rec E331_R_gb_sub05 $TA
else
  log "no $SUB: identified-direction fits skipped"
fi
for i in $(seq 1 60); do [ -f $TB/truth.json ] && break; [ $i -eq 1 ] && log "waiting for $TB"; sleep 300; done
if [ -f $TB/truth.json ]; then
  fit E331_R_tB_full --e331-targets $TB; rec E331_R_tB_full $TB
  [ -f $SUB ] && { fit E331_R_tB_sub05 --e331-targets $TB --subspace $SUB $W; rec E331_R_tB_sub05 $TB; }
else
  log "no $TB after 5 h: recovery B skipped for now"
fi
fit E331_G_scratch_noinj --freeze-knobs $INJ
fit E331_G_scratch_noinjsext --freeze-knobs $INJ $SEXT
fit E331_R_gb_noinj --e331-targets $TA --freeze-knobs $INJ; rec E331_R_gb_noinj $TA
fit E331_R_gb_noinjsext --e331-targets $TA --freeze-knobs $INJ $SEXT; rec E331_R_gb_noinjsext $TA
if [ -f $TB/truth.json ]; then
  fit E331_R_tB_noinj --e331-targets $TB --freeze-knobs $INJ; rec E331_R_tB_noinj $TB
  fit E331_R_tB_noinjsext --e331-targets $TB --freeze-knobs $INJ $SEXT; rec E331_R_tB_noinjsext $TB
fi
log "GPU queue done"
