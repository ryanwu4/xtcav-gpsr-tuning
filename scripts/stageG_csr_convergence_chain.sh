#!/bin/bash
# CSR convergence test (Ryan 11-10) after the pilot: waits for the pilot's tracking and for the pre-generated 1e5 /
# 1e6 beams, then runs the six variants on Bmad 20261023 within 64 cores: the three single-thread variants (2 rows
# each) beside n1e6_b40 (2 rows x 28 threads), then n1e6_b160 and n1e6_b320 (2 rows x 30 threads each). Afterwards the
# CPU queue's list is restored to the recovery-fit checks (results/stageG/queue/cpu_items.recovery_only.txt).
#   scripts/stageG_csr_convergence_chain.sh   (log results/stageG/logs/csr_convergence_chain.log)
set -u
XG=/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning
cd $XG
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
until grep -q "^Done" data/s2e_pilot_2026-11-10/run.log 2>/dev/null; do sleep 120; done
until grep -q "beams done" results/stageG/logs/csr_convergence_beams_n1e6.log 2>/dev/null \
   && grep -q "beams done" results/stageG/logs/csr_convergence_beams_n100k.log 2>/dev/null; do sleep 120; done
log "pilot tracked and beams ready; CSR convergence rows start"
for v in n50k_b40 n50k_b160 n100k_b40; do
  scripts/stageG_probe_run_bmad20261023.sh s2e_csrconv_$v >> results/stageG/logs/csr_convergence_$v.log 2>&1 &
done
TWOBUNCH_BMAD_THREADS=28 scripts/stageG_probe_run_bmad20261023.sh s2e_csrconv_n1e6_b40 >> results/stageG/logs/csr_convergence_n1e6_b40.log 2>&1
wait
log "n50k_b40 / n50k_b160 / n100k_b40 / n1e6_b40: $(for v in n50k_b40 n50k_b160 n100k_b40 n1e6_b40; do grep -h '^Done' data/s2e_csrconv_$v/run.log | cut -c1-40; done | tr '\n' ' ')"
for v in n1e6_b160 n1e6_b320; do
  TWOBUNCH_BMAD_THREADS=30 scripts/stageG_probe_run_bmad20261023.sh s2e_csrconv_$v >> results/stageG/logs/csr_convergence_$v.log 2>&1
  log "$v: $(grep -h '^Done' data/s2e_csrconv_$v/run.log | cut -c1-40)"
done
cp results/stageG/queue/cpu_items.recovery_only.txt results/stageG/queue/cpu_items.txt
log "CSR convergence rows done; CPU queue list restored (recovery-fit checks)"
