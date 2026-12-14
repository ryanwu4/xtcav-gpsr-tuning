# The 12-03 LPS fit's settings (Ryan's 12-04 interview; docs/stageG_log.md 12-04). Sourced by the d1203 queue scripts.
#   delay N(10.7, 0.75) ps as approved; TCAV0 + the 1.6 nC Impact-T grid put the fitted window near 12.5 ps (box ends 12.0)
#   pulses at May's TCAV0-matched 1.86 / 2.24 ps +-0.3 (today's TCAV0 widths are 1.2-1.4x May's, beyond the box)
#   charge 1610 pC +-6 %; drive share 0.75 +-0.05 -> drive_fraction 0.714 +-0.055 (pulses charge model)
#   L0B -10.5 +-0.3; L1 session N(0, 3) on the readback; L2 session N(0, 3) about the separation anchor (D1203_L2_REF)
#   one L2 gain N(0.88, 0.05); movers 0 +- 1 mm; FF correctors 0 +- 0.015; hard limits at 2 sigma
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
PY=/home/rwu4/miniconda3/envs/slac-rl/bin/python
MODEL=cnf_h_long_nolatent_boxcentre
MOVERS="S1EL_xOffset S1EL_yOffset S2EL_xOffset S2EL_yOffset S2ER_xOffset S2ER_yOffset S1ER_xOffset S1ER_yOffset"
D="distgen:t_dist:dists:d2:avg_t:value"
Q="distgen:total_charge:value"
D1203_ARGS="--sessions D1203 --variant A --model $MODEL --beam-frame --chunk 8 --restarts 1 --charge-model pulses \
 --no-row-correction --shared-gain --gain-centre D1203 0.88 --gain-sigma D1203 0.05 --hard-sigma D1203 2 \
 --hard-sigma-inputs D1203 2 --ff-correctors-zero D1203 0.015 --l1-session D1203 0 3 --l2-session D1203 0 3 \
 --pulse-lengths D1203 1.86 2.24 --base D1203 $Q 1610 --sigma D1203 $Q 97 --base D1203 $D 10.7 --sigma D1203 $D 0.75 \
 --base D1203 drive_fraction 0.714 --sigma D1203 drive_fraction 0.055 --base D1203 L0BPhaseSet -10.5 \
 --sigma D1203 L0BPhaseSet 0.3 --box-bounds D1203"
for M in $MOVERS; do D1203_ARGS="$D1203_ARGS --sigma D1203 $M 0.001"; done
# 12-05: injector settings from the updated setup doc (XTCAV_analysis/Two-bunch setup 12_3_26.pdf, Day 2, 12-04 ~09:00;
# docs/stageG_log.md 12-05 01:40). Append after D1203_ARGS (later options win):
#   delay  Schottky extinction, drive -13.8 deg after the witness re-zero = 13.4 ps (12-03 setup 10.79 deg + '+2 ps with
#          PS delay'); past the surrogate's 12.0 ps -> centre 12.0 +- 0.5 (limits 11.0-12.0)
#   pulses injector-TCAV sigma_z 410.9 / 680.2 um (GUI, TCAV-off size removed; +-27 % calibration) through the 1.6 nC
#          Impact-T grid (11-22 E300 method) -> witness 1.21, drive 1.54 ps +-0.3
#   share  emittance-scan charges 437 / 1252 / 1608 pC (12-03: 411 / 1217 / 1606) -> share 0.74-0.75 -> input 0.70
#   charge 1606-1608 pC on both days -> 1610 +- 16 (Ryan 12-04 22:10 for the evening refit)
D1203_DOC1205="--base D1203 $D 12.0 --sigma D1203 $D 0.5 --pulse-lengths D1203 1.21 1.54 --base D1203 drive_fraction 0.70 \
 --sigma D1203 $Q 16"
export XTCAV_TWOBUNCH_ROOT=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff OMP_NUM_THREADS=1 \
  XTCAV_ROWFIT_WORKERS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$XG/src
L=$XG/results/stageG/logs
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
