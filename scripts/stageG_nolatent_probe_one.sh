#!/bin/bash
# The Bmad probe of further fits of the repeat with the long no-latent surrogate, with the queue's own routine
# (nprobe in scripts/stageG_nolatent_lib.sh: one tracking campaign at a time across the chains, scored on GPU 0).
# For fits the queue does not probe, e.g. the second schedules of scripts/stageG_nolatent_continue.sh.
# Arguments: FIT_TAG...  ->  data/s2e_efb_probe_<SESSION>_nolatent_norowcorr_<rest of the tag>/score.json
# A fit that has no result is skipped.
#   nohup setsid systemd-run --user --scope --quiet --unit=stageG-nolatent-probe-one bash scripts/stageG_nolatent_probe_one.sh \
#     E331_H_long_nolatent_norowcorr_prior_cont >> results/stageG/logs/nolatent_probe_one.log 2>&1 < /dev/null &
set -u
GPU=0
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
. scripts/stageG_efb_chain_lib.sh
. scripts/stageG_nolatent_lib.sh
for T in "$@"; do
  done_fit $T || { log "$T has no result; no probe"; continue; }
  N=s2e_efb_probe_${T%%_*}_nolatent_norowcorr_${T#*_norowcorr_}
  nprobe $N $T || log "$N: no score"
done
log "chain ended"
