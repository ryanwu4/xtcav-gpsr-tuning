#!/bin/bash
# GPU 1 goes back to Ryan at 00:30 on 11-14 (the two-day full-box window of 11-12 00:30). At 00:25 any stage-1
# recipe run still training on GPU 1 is stopped and resumed on GPU 0 from its newest full checkpoint (last.ckpt sits
# at the best validation epoch, so a periodic snapshot can be newer), with a new snapshot-scoring chain on GPU 0.
# Runs that have finished training by then are left alone (their scoring takes minutes).
#   nohup setsid bash scripts/stageG_gpu1_handback.sh > results/stageG/logs/gpu1_handback.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
TB=/home/rwu4/photoinjector-rl/twobunch-s2e-rl
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
cd $XG
until [ "$(date +%s)" -ge "$(date -d '2026-11-14 00:25' +%s)" ]; do sleep 60; done
move() {   # tag epochs val extra
  local RUN=$TB/trained/energyfb_stage1_mfff_$1_2026-11-11
  [ -f $RUN/checkpoints/final_ema.ckpt ] && { log "$1 finished training, left alone"; return; }
  local P
  for pat in "stageG_stage1_score_snaps.sh 1 $1" "stageG_stage1_train_one.sh $1 " "energyfb_stage1_mfff_$1_2026-11-11"; do
    for P in $(pgrep -f "$pat"); do kill $P 2>/dev/null; done
  done
  for i in $(seq 30); do pgrep -f "energyfb_stage1_mfff_$1_2026-11-11" > /dev/null || break; sleep 5; done
  for P in $(pgrep -f "energyfb_stage1_mfff_$1_2026-11-11"); do kill -9 $P 2>/dev/null; done
  local C=$(ls -t $RUN/checkpoints/last.ckpt $RUN/checkpoints/snap-epoch=*.ckpt 2>/dev/null | head -1)
  [ -z "$C" ] && { log "$1: no checkpoint to resume from, not restarted"; return; }
  log "$1 stopped on GPU 1, resumed on GPU 0 from $(basename $C)"
  EXTRA="$4 --resume $C" nohup setsid bash scripts/stageG_stage1_train_one.sh $1 $2 $3 0 > results/stageG/logs/stage1_train_$1.log 2>&1 < /dev/null &
  nohup setsid bash scripts/stageG_stage1_score_snaps.sh 0 $1 > results/stageG/logs/stage1_score_snaps_$1_gpu0.log 2>&1 < /dev/null &
}
move r3_combo 1000 2 "--lr 3e-3 --warmup-epochs 25 --w-mean 4 --w-cov 2 --resample-p 512 --save-every-n-epochs 100"
move r3_half_p512 2056 4 "--lr 1e-3 --resample-p 512 --save-every-n-epochs 206"
log "GPU 1 handed back: $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')"
