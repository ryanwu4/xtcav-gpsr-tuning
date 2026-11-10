#!/usr/bin/env bash
# As stageG_energyfb_probe_run.sh, but on the newer Bmad build (env bmad1023-csr3d-scratch: Bmad 20261023, pytao 1.3.3;
# every other package falls back to bmad-qpad-dev's site-packages) and the lattice mirror for the newer Tao
# (results/stageG/bmad1023_mirror_noL1XFwake: FACET2-S2E 8837d9f with the tao init datum / plot lists commented out,
# built with stageD2_csr3d_probe.build_mirror). For version comparisons of single rows.
#   scripts/stageG_bmad1023_probe_run.sh s2e_efbval8_cavity_bmad1023
set -u
NAME=$1
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
WT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_energyfb
N=/home/rwu4/miniconda3/envs/bmad1023-csr3d-scratch
Q=/home/rwu4/miniconda3/envs/bmad-qpad-dev/lib/python3.13/site-packages
export FACET2_S2E_ROOT=$XG/results/stageG/bmad1023_mirror_noL1XFwake
OUT=$XG/data/$NAME
[ -f $OUT/manifest.json ] || { echo "no $OUT/manifest.json"; exit 1; }
cd $WT
ulimit -s unlimited
echo "[$(date +%H:%M)] $NAME start ($(git rev-parse --short HEAD), Bmad 20261023)"
PYTHONPATH=$WT/src:$FACET2_S2E_ROOT/src:$N/lib/python3.13/site-packages:/home/rwu4/photoinjector-rl/facet2-twobunch-cnf/src:$Q \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 $N/bin/python -u -m twobunch_s2e_rl.datagen.injector_campaign \
  $OUT/config.yaml > $OUT/run.log 2>&1
echo "[$(date +%H:%M)] $NAME exit $?"
