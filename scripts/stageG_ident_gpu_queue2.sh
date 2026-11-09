#!/bin/bash
# Stage G identifiability study, follow-ups on GPU 0 (my calls under Ryan's 11-08 autonomy grant: the two-surrogate fit,
# stronger priors). GPU 1 is reserved for Ryan. Starts beside the first GPU queue (stageG_ident_gpu_queue.sh, pid 507511):
#   0. while it runs: for each finished recovery fit with every input free (full, identified directions), the surrogate's
#      image loss on the line from the true state to the fitted one (stageG_truth_loss.py, ~40 s a point beside the fit),
#      with the fit's surrogate and with the BC20 fine-tuned one
#   then, once it has exited, one fit at a time:
#   1. recovery B, two surrogates (from-scratch + BC20 fine-tuned MFFF, --model2)
#   2. recovery B, knob prior 1e-2 (100x the default 1e-4)     3. recovery B, knob prior 1e-3
#   4. real data, two surrogates (-> Bmad check on stageG_ident_cpu_queue2.sh)
#   5. recovery A, two surrogates
#   setsid nohup scripts/stageG_ident_gpu_queue2.sh >> results/stageG/logs/ident_gpu_queue2.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
cd $XG
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
C="--sessions E331 --variant A --model cnf_g_scratch --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --l2-session E331 6 2 --l1-session E331 -1.5 2 --veff-sigma E331 0.10 --veff-bound E331 0.10"
SUB=results/stageG/identifiability/subspace_E331_scratch_prior_cut0.05.json
TA=results/stageG/truth/gb
TB=results/stageG/truth/tB
L=results/stageG/logs
Q1=507511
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
  done_fit $1 && $PY scripts/stageG_recovery_score.py results/stageE/fits/$1.json $2 --subspace $SUB 2>&1 | tail -1
}
tl() {   # tag truth_dir
  local f=results/stageE/fits/$1
  done_fit $1 || return 0
  [ -f $f.truthloss.json ] || $PY scripts/stageG_truth_loss.py $f.json $2 --t 0 0.5 1 --device cuda 2>&1 | tail -1
  [ -f $f.truthloss_cnf_g_bc20.json ] || $PY scripts/stageG_truth_loss.py $f.json $2 --t 0 1 --device cuda \
    --model cnf_g_bc20 2>&1 | tail -1
}
log "GPU queue 2 started (pid $$)"
R1="E331_R_gb_sub05:$TA E331_R_tB_full:$TB E331_R_tB_sub05:$TB"
while kill -0 $Q1 2>/dev/null; do
  for it in $R1; do tl ${it%%:*} ${it#*:}; done
  sleep 300
done
for it in $R1; do tl ${it%%:*} ${it#*:}; done
log "first GPU queue gone: $(tail -1 $L/ident_gpu_queue.log)"
fit E331_R_tB_twin --e331-targets $TB --model2 cnf_g_bc20; rec E331_R_tB_twin $TB; tl E331_R_tB_twin $TB
fit E331_R_tB_lam1e2 --e331-targets $TB --lambda-reach 1e-2; rec E331_R_tB_lam1e2 $TB; tl E331_R_tB_lam1e2 $TB
fit E331_R_tB_lam1e3 --e331-targets $TB --lambda-reach 1e-3; rec E331_R_tB_lam1e3 $TB; tl E331_R_tB_lam1e3 $TB
fit E331_G_scratch_twin --model2 cnf_g_bc20
fit E331_R_gb_twin --e331-targets $TA --model2 cnf_g_bc20; rec E331_R_gb_twin $TA; tl E331_R_gb_twin $TA
log "GPU queue 2 done"
