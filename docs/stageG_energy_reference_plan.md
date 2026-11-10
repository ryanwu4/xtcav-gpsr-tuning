# Plan: test the S2E energy reference (2026-11-09, Ryan: high priority)

**Question.** Our Bmad tracking sets each linac's lattice gain, so the wakes leave the beam 1-2 % below the bend energies. On the machine the feedbacks hold the beam at them. Does holding the beam's energy, as the machine does, change how well Bmad matches the E331 images?

**Background.** docs/facet2_s2e_daq_loader_comparison.md section 2.1: the beam is 4-7 mm off axis at the BC20 sextupoles and every magnet acts 1-2 % strong on it. Sergei's branch (KirikaUeno reorganized, bca9b04) uses a cavity feedback on the tracked beam with held magnet fields.

## 1. Implementation (local only: new branch and worktree, the running queue untouched)

- **Branch.** `stageG-energyfb` off `stageF-campaign` (bf40a5e, the code every Bmad probe ran) in twobunch-s2e-rl/.worktrees/stageG_energyfb. FACET2-S2E stays at 361671f: port the few functions instead of switching versions.
- **sim/bmad.track(..., energy_feedback=None | "cavity" | "assert"),** set from a probe config key. After setLattice and apply_l2_split, before trackBeam:
  - **"cavity"** (the machine's way, after the branch):
    1. **Hold the fields:** field_master = T on quadrupole / sextupole / octupole / kickers, so the fields stay at the values setLattice gave for the design energies and K follows P0C. Record the SBend fields and keep them with DB_FIELD after the feedback (the branch's treat_dipoles, which keeps the geometry).
    2. **Feedback:** for each feedback point in turn, track from L0AFEND to the point, read the live, charge-weighted mean energy, and scale that section's gradients by one common factor so the beam hits the target. Re-track once to confirm (converged to < 0.05 %). The points: L0B -> BX0FBEG (DL10), L1 -> BC11CBEG, L2 -> ENDL2F (BC14), L3 -> ENDL3F_2 (BC20). Targets = 125 / 335 / 4500 / 10000 MeV plus the row's L0B / L1 / L2 / L3 energy-offset knobs, so the knobs become feedback setpoint offsets. Scaling all L2 gradients uniformly keeps the split topology's phases.
    3. **Cost:** about 2x a row (each section tracked twice, then the final pass).
  - **"assert"** (cheap bracket): trackBeam's centerBC14 / centerBC20 with assertBC14Energy / assertBC20Energy at the same targets. Every particle's energy is shifted by the same amount at BEGBC14 / BEGBC20 and the beam is centred; no chirp change, no BC11 fix. About 1x cost.
- **Diagnostics recorded per row** (add_saved_at the BC20 sextupoles):
  - beam mean energy at the four feedback points and P0C there;
  - centroid x and energy spread at S1EL / S2EL / S2ER / S1ER;
  - sigma_z at BL11356 / BL14888;
  - the section scale factors;
  - fields of a few check magnets (Q5FF, S2EL, a linac quad) before and after the feedback.
- **Runner:** a copy of stageF_bmad_probe_run.sh pointing at the new worktree. The running script is not edited.

## 2. Validation before any probe (CPU, 2 cores beside the queue's probe, ~1 h)

- Two single rows (E331 16022 and 16029, middle fitted step, prior state), baseline vs "cavity", with the same beam and seed.
- Pass if:
  - the energies at the four points are at their targets;
  - the check-magnet fields are unchanged;
  - P0C rises about 1 %;
  - the BC20 sextupole centroid offsets go from 4-7 mm to < 0.5 mm;
  - the baseline row reproduces the existing probe row bit for bit.
- Also render both rows' images through the fit's Cheetah chain and compare to the measured images.

## 3. Bmad A/B probes (paired: same rows, seeds and injector beams as the existing probes)

Pairing: copy each old probe's manifest (same rows and knobs) and its beams/ directory. injector_campaign caches the Impact-T beams by settings hash under <out>/beams/<key>/, so none are rerun. The Bmad seed per row comes from bmad_seed(cfg, row).

| Probe | State | Mode | Rows | CPU (60 workers) |
|---|---|---|---|---|
| P1 | E331 prior state (gs_reset) | cavity | 237 | ~2.6 h |
| P2 | E331 5 % cut fitted state (sub05) | cavity | 237 | ~2.6 h |
| P3 (optional) | E331 prior state | assert | 237 | ~1.3 h |
| P4 (optional) | E331 full-fit state (gs) | cavity | 237 | ~2.6 h |

Each probe is scored against the measured images with the existing scorer (~35 min, 16 threads).

**What to compare,** per state, new vs old Bmad:
- the median image distance to the measured images;
- per run and per step;
- separation and witness length;
- the sextupole centroids;
- where the model's BC14 compression peak sits in L2 (a re-done BLEN anchor, which shows how the energy reference moves the L2 offsets).

**Reading:**
- The prior state is the clean test, since nothing was fitted.
- The fitted states were optimized in the old frame, so a fair fitted comparison needs a new-frame surrogate.
- Surrogate vs Bmad will get worse by construction (the surrogate is trained in the old frame).

## 4. Then

- **If Bmad vs measured improves materially:** every training campaign carries the deficit. That means a feedback campaign (about 2x Bmad cost) and a retrain before further fits; that is a separate decision.
- **If not:** document it and drop the matter.
- **Either way, BC11 BLEN anchoring of L1 comes after** (Ryan 11-09: trust BLEN levels within one session). The feedback changes the BC11 energy and the L1 chirp, so the L1 -> BLEN mapping should be built in the final energy frame. Outline:
  1. save the BL11356 beams in the probes;
  2. model the BLEN signal (a coherent-power proxy, like the BC14 anchor);
  3. per session, fit one detector gain plus each run's L1 so that the model BLEN matches the measured levels;
  4. replace the PACT anchors.
