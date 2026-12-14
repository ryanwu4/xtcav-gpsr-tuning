#!/usr/bin/env bash
# 12-12 COPY of stageG_campaign_run_cleanenv.sh for the retrain batches (plan step 5): twobunch-s2e-rl branch stageG-retrain3
# (worktree .worktrees/stageG_retrain3: the 39-input frame xtcav29_l0b25_inj13f and the per-side BC20 quad hook); otherwise identical.
# Original header: Production tracking run on the clean env bmad-qpad-20261023-clean (Bmad 20261023, pytao 1.3.3, own Impact-T;
# see its README.txt), twobunch-s2e-rl branch stageG-energyfb, lattice FACET2-S2E local branch
# no-l1xf-wake (no L1XF X-band wake, tao init readable by the newer Tao). As stageG_probe_run_bmad20261023.sh, which
# stays unchanged while runs use it; this copy also takes an absolute campaign folder.
#   scripts/stageG_campaign_run_bmad20261023.sh s2e_pilot_2026-11-10 | /abs/path/to/campaign_folder
set -u
NAME=$1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
WT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_retrain3
export FACET2_S2E_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake
case $NAME in /*) OUT=$NAME; NAME=$(basename $OUT);; *) OUT=$XG/data/$NAME;; esac   # a name under data/, or an absolute folder
[ -f $OUT/manifest.json ] || { echo "no $OUT/manifest.json"; exit 1; }
cd $WT
ulimit -s unlimited
# Impact-T (ImpactTexe) is only in bmad-qpad-dev: found through PATH for rows that need a new injector beam
export PATH=/home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean/bin:$PATH
echo "[$(date +%H:%M)] $NAME start (twobunch $(git rev-parse --short HEAD), FACET2-S2E $(git -C $FACET2_S2E_ROOT rev-parse --short HEAD), Bmad 20261023)"
PYTHONPATH=$WT/src:$FACET2_S2E_ROOT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  $OUT/config.yaml > $OUT/run.log 2>&1
echo "[$(date +%H:%M)] $NAME exit $?"
