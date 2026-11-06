#!/bin/bash
# Stage G: after the Bmad probe of the BC20 model's E331 fit (data/s2e_probe_E331_gb) finishes, score it (Bmad vs
# surrogate vs measured at the fitted and reset states) and the bunch-length moments of c_g_bc20 / c_f on its beams.
# CPU only (both GPUs are busy with the fit queue and the scratch training).
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16
cd $XG
until grep -q "s2e_probe_E331_gb exit" results/stageF/logs/s2e_probe_E331_gb.log 2>/dev/null; do sleep 120; done
echo "[$(date +%H:%M)] probe: $(tail -1 results/stageF/logs/s2e_probe_E331_gb.log); $(grep -c '"success": true' data/s2e_probe_E331_gb/sample_*[0-9].json | grep -c ':1') rows succeeded"
PYTHONPATH=src $PY scripts/stageF_score_bmad_probe.py s2e_probe_E331_gb --device cpu 2>&1 | grep -v "Warning\|curve_fit\|detach" | tail -4
for m in cnf_g_bc20 cnf_f; do
  PYTHONPATH=src $PY scripts/stageF_probe_moments.py s2e_probe_E331_gb --model $m --device cpu 2>&1 | grep -v "Warning\|detach" | tail -3
done
echo "[$(date +%H:%M)] probe scoring done"
