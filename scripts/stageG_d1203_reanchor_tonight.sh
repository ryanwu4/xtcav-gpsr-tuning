#!/usr/bin/env bash
# Re-anchor for the 12-04 slice-BPM block, one command (12-04 07:45): tonight's first deploy step records ->
# targets as one block -> energy-budget L2 per step with 12-03's centring and live-model regression -> fit of the
# block's L1 / L2 offsets on the fitted 12-03 state (option A) -> the `slicebpm_runtime.py init` line.
#   scripts/stageG_d1203_reanchor_tonight.sh RECORDS_FOLDER T0 T1 [FIT_JSON]
#   e.g. scripts/stageG_d1203_reanchor_tonight.sh ../facet2-twobunch-rl-deploy/data/srv01/2026-12-04_S1 18:00 18:15
# RECORDS_FOLDER: the deploy's step records pulled with to_srv01/from_srv01.sh; T0 / T1: the window (HH:MM).
# -> results/stageG/d1203/tonight/{selection.json, selection_eb.json, targets/, machine_config*/, reanchor_tonight.*}
set -euo pipefail
cd "$(dirname "$0")/.."
REC=$(realpath "$1"); T0=$2; T1=$3
FIT=${4:-results/stageE/fits/D1203_E_prior.json}
OUT=results/stageG/d1203/tonight
CENTRE=results/stageG/d1203/machine_config_eb/B00.json
. scripts/stageG_d1203_lib.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$OUT"
echo "[$(date +%H:%M:%S)] targets: $REC $T0-$T1"
$PY scripts/stageG_d1203_targets.py --rec "$REC" --t0 "$T0" --t1 "$T1" --one-block N00 --out "$OUT" 2>&1 | grep -v Warn | tail -n 15
echo "[$(date +%H:%M:%S)] energy-budget L2 (12-03 centring and regression)"
$PY scripts/stageG_d1203_eb_configs.py --sel "$OUT/selection.json" --rec "$REC" --out-dir "$OUT/machine_config_eb" \
    --out-sel "$OUT/selection_eb.json" --centre-from "$CENTRE"
echo "[$(date +%H:%M:%S)] re-anchor on $FIT"
$PY scripts/stageG_d1203_reanchor.py "$FIT" "$OUT/selection_eb.json" --tag tonight --out-dir "$OUT" 2>&1 \
    | grep -v Warn | grep -v "^  lbfgs\|^  L2 offset"
echo "[$(date +%H:%M:%S)] done: $OUT/reanchor_tonight.json, $OUT/reanchor_tonight.png"
