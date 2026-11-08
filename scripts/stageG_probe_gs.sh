#!/bin/bash
# Stage G (Ryan 11-08 ~13:35): Bmad probe of the from-scratch MFFF model's E331 fit, streak bounded (E331_G_scratch_vb10):
# its fitted and reset states at all 237 fitted-window steps (data/s2e_probe_E331_gs, built by stageF_make_bmad_probe.py),
# run with the Stage F campaign's runner (100 workers, CPU), then scored like the BC20 model's probe (s2e_probe_E331_gb):
# Bmad vs surrogate vs measured at both states, and the bunch-length moments of c_g_scratch / c_g_bc20 on its beams.
# Scoring on CPU (GPU 0 has the joint fit, GPU 1 stays free).
#   setsid nohup scripts/stageG_probe_gs.sh >> results/stageF/logs/s2e_probe_E331_gs.log 2>&1 < /dev/null &
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
P=s2e_probe_E331_gs
cd $XG
echo "[$(date '+%m-%d %H:%M')] probe chain started (pid $$)"
scripts/stageF_bmad_probe_run.sh $P
echo "[$(date '+%m-%d %H:%M')] $(grep -l '"success": true' data/$P/sample_*[0-9].json | wc -l) of 474 rows succeeded"
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16
PYTHONPATH=src $PY scripts/stageF_score_bmad_probe.py $P --device cpu 2>&1 | grep -v "Warning\|curve_fit\|detach" | tail -4
for m in cnf_g_scratch cnf_g_bc20; do
  PYTHONPATH=src $PY scripts/stageF_probe_moments.py $P --model $m --device cpu 2>&1 | grep -v "Warning\|detach" | tail -3
done
echo "[$(date '+%m-%d %H:%M')] probe scoring done"
