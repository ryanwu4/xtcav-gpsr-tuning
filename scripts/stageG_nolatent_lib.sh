# Shared by the chains that repeat the state fits with the long no-latent surrogate (scripts/stageG_nolatent_fits.sh,
# scripts/stageG_nolatent_joint.sh). Source it after cd to the repo and after scripts/stageG_efb_chain_lib.sh.
# Do not edit while one of those chains runs.
#   ALL, SE300, SE331     fit options common to every fit, and each day's own (Ryan 11-25: no row correction on any
#                         side, charge model from the pulses, sextupole movers 0 +- 1 mm; otherwise the set-ups of
#                         scripts/stageG_e300_norowcorr.sh and scripts/stageG_e331_norowcorr.sh)
#   gpu_ok G              room for a fit on GPU G (GPU 1 only after 30 min without another user's process on it)
#   nprobe NAME TAG       Bmad rows of TAG's fitted state (56 workers), then scored -> data/NAME/score.json; one
#                         tracking campaign at a time across the chains (lock), scoring on GPU 0 once it has room
MODEL=cnf_h_long_nolatent_boxcentre
BUNDLE=models/c_h_long_nolatent_ema
NEED_FIT=47000              # MiB free on a GPU before a fit starts there (a single-day fit takes about 45 GB)
NEED_SCORE=4000             # MiB free on GPU 0 before a probe is scored there (measured: 2.2 GB reserved)
MOVERS="S1EL_xOffset S1EL_yOffset S2EL_xOffset S2EL_yOffset S2ER_xOffset S2ER_yOffset S1ER_xOffset S1ER_yOffset"
ALL="--model $MODEL --e300-windows step_selection_bmadsign.json --beam-frame --chunk 8 --restarts 1 --charge-model pulses --no-row-correction"
SE300="--veff-sigma E300 0.10 --veff-bound E300 0.10 --gain-sigma E300 0.1 --gain-centre E300 0.88 --hard-sigma E300 2 --hard-sigma-inputs E300 2 --ff-correctors-zero E300 0.015 --l1-session E300 0.5 1 --l2-session E300 -2 2 --e300-bc14-peg --pulse-lengths E300 1.56 2.15 --base E300 distgen:total_charge:value 1637 --base E300 drive_fraction 0.65 --base E300 SOL10111:solenoid_field_scale -0.24688 --sigma E300 distgen:t_dist:dists:d2:avg_t:value 1.0 --sigma E300 drive_fraction 0.05 --box-bounds E300"
SE331="--veff-sigma E331 0.10 --veff-bound E331 0.10 --gain-sigma E331 0.1 --gain-centre E331 0.88 --hard-sigma E331 2 --hard-sigma-inputs E331 2 --ff-correctors-zero E331 0.015 --l1-session E331 0.5 1 --l2-session E331 3 2 --e331-delay-tcav0 0.3 --base E331 drive_fraction 0.692 --box-bounds E331"
for M in $MOVERS; do SE300="$SE300 --sigma E300 $M 0.001"; SE331="$SE331 --sigma E331 $M 0.001"; done
Q=results/stageG/logs/nolatent_queue
mkdir -p $Q

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | tr -d ' '; }
others_on() {               # a compute process of another user on GPU $1
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $1); do
    [ "$(ps -o user= -p $p 2> /dev/null | tr -d ' ')" = "$USER" ] || return 0
  done
  return 1
}
gpu_ok() {                  # room for a fit on GPU $1 (NEED MiB, default NEED_FIT); GPU 1 only after 30 min without another user's process on it
  local i NEED=${2:-$NEED_FIT}
  [ "$(gpu_free $1)" -ge $NEED ] 2> /dev/null || return 1
  [ $1 = 0 ] && return 0
  for i in $(seq 30); do
    others_on $1 && return 1
    [ "$(gpu_free $1)" -ge $NEED ] 2> /dev/null || return 1
    sleep 60
  done
  return 0
}
nprobe() {
  local NAME=$1 TAG=$2
  [ -f data/$NAME/score.json ] && return 0
  if [ ! -f $Q/$NAME.tracked ]; then
    (
      flock 8                                    # one tracking campaign at a time across the chains
      until ! pgrep -u $USER -f "[i]njector_campaign |[s]tageG_efb_make_probe|[s]tageG_campaign_run_cleanenv" > /dev/null; do sleep 30; done
      if [ ! -f data/$NAME/manifest.json ]; then
        CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY scripts/stageG_efb_make_probe.py --name $NAME --workers 56 \
          --point fit results/stageE/fits/$TAG.json fitted > $L/probe_${NAME}_make.log 2>&1 || { log "$NAME: probe not built (see $L/probe_${NAME}_make.log)"; exit 1; }
      fi
      log "$NAME tracking started"
      systemd-run --user --scope --quiet -p MemoryMax=250G -p MemorySwapMax=0 bash scripts/stageG_campaign_run_cleanenv.sh $NAME > $L/probe_${NAME}_run.log 2>&1
      log "$NAME tracking: $(tail -n 1 data/$NAME/run.log | cut -c1-120)"
      touch $Q/$NAME.tracked
    ) 8> $Q/campaign.lock || return 1
  fi
  until [ "$(gpu_free 0)" -ge $NEED_SCORE ] 2> /dev/null; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 $PY scripts/stageF_score_bmad_probe.py $NAME > $L/probe_${NAME}_score.log 2>&1
  [ -f data/$NAME/score.json ] && log "$NAME scored" || { log "$NAME not scored (see $L/probe_${NAME}_score.log)"; return 1; }
}
