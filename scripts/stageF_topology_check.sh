#!/usr/bin/env bash
# Stage F (Ryan 11-04): before pooling single-topology (old) and split (new) campaign rows on the vector-sum
# L2 phase phi_eq, check that the two topologies give the same separation / energy-lobe / BC14 curves at equal
# phi_eq. Single topology (all L2 at one phase = phi_eq), otherwise exactly the stageF_jac_base settings
# (matched beam, L0B -13, no L1 ramp, specswap, pad 16, every 2nd step); l2ref = phi_eq of the split anchor
# (results/stageF/l2_split_to_phieq.json): 16022 -51.61 -> -43.495, 16029 -51.36 -> -43.278.
set -u
cd /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/bmad-qpad-dev/bin/python
B=results/stageF/injector_grid/E331_best_d8.16_sw1.86_sd2.24/beam_L0AFEND.h5
export PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/src MPLBACKEND=Agg BMAD_OMP_THREADS=8
for spec in "E331_16022 -43.495" "E331_16029 -43.278"; do
  set -- $spec
  nice -n 5 $PY -u scripts/stageE_s2e_scan.py $1 --l2ref=$2 --pad 16 --stride 2 --spectrometer-swap --topology single \
      --beam $B --l0b -13 --no-l1-ramp --outtag stageF_topo_single > results/stageF/logs/topo_single_$1.log 2>&1 &
done
wait
