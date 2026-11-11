#!/usr/bin/env bash
# RETIRED 2026-11-11: the provisional env bmad-qpad-20261023 was removed (Ryan); use scripts/stageG_campaign_run_cleanenv.sh.
# Production tracking run on the newer Bmad build (Ryan 11-10): env bmad-qpad-20261023 (Bmad 20261023, pytao 1.3.3;
# see its README_provisional.txt), twobunch-s2e-rl branch stageG-energyfb, lattice FACET2-S2E local branch
# no-l1xf-wake (no L1XF X-band wake, tao init readable by the newer Tao). Same use as stageG_energyfb_probe_run.sh.
#   scripts/stageG_probe_run_bmad20261023.sh s2e_pilot_2026-11-10
set -u
NAME=$1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
WT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_energyfb
export FACET2_S2E_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake
OUT=$XG/data/$NAME
[ -f $OUT/manifest.json ] || { echo "no $OUT/manifest.json"; exit 1; }
cd $WT
ulimit -s unlimited
# Impact-T (ImpactTexe) is only in bmad-qpad-dev: found through PATH for rows that need a new injector beam
export PATH=$PATH:/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin
echo "[$(date +%H:%M)] $NAME start (twobunch $(git rev-parse --short HEAD), FACET2-S2E $(git -C $FACET2_S2E_ROOT rev-parse --short HEAD), Bmad 20261023)"
PYTHONPATH=$WT/src:$FACET2_S2E_ROOT/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  /home/rwu4/miniconda3/envs/bmad-qpad-20261023/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  $OUT/config.yaml > $OUT/run.log 2>&1
echo "[$(date +%H:%M)] $NAME exit $?"
