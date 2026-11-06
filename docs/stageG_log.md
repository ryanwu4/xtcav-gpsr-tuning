# Stage G: MFFF output plane and BC20 re-sampling

The 11-05 deploy optics_test (facet2-twobunch-rl-deploy data/srv01/2026-11-05_S8) showed the S20 optics outside the fit priors and the surrogate's training box (docs/stageE_log.md 11-05 ~21:40 / ~22:15). Ryan (11-05): fix the coverage first; it takes priority over the ongoing runs because it corrects known simulation deficiencies.

## 11-05 decisions (interview)
- Output plane: move the surrogate output from XTCAVF to MFFF. Q5FF / Q4FF / Q3FF and the four thin FF correctors (XC1FF, YC1FF, YC2FF, XC3FF) go into the differentiable segment, exactly and at any setting. There are only linear elements between MFFF (979.0 m) and XTCAVF (987.1 m).
- Inputs: 39 - 7 + 5 = 37. The new inputs are the right-minus-left sextupole differences S1ER_dkG / S2ER_dkG / S3ER_dkG and the BC20 launch quads Q19851kG / Q19871kG.
- c_f (old frame) finishes and its queued fits run, but the MFFF training preempts them when it is ready.
- Early MFFF model: tonight on GPU 1, warm-started from c_b3w2f_ema (knob surgery: the dropped inputs folded at their box centres, the new ones as zero columns), on the re-referenced existing pool. It is fine-tuned later on the BC20 block.
- BC20 block: 3000 rows crossed with Stage F's cached Impact-T beams, Bmad only.
  - Sextupoles: 80 % in the measured region (S1EL 1000-1700, S2EL -3600..-2800, S3EL -1300..-1000), 20 % at golden +-10 %.
  - L/R asymmetry: +-300 kG.
  - LI19 851 / 871: +-12 % around the 04-15 readbacks.
  - Movers: golden +-0.75 mm, with a 20 % tail to +-1.5 mm.
  - Linac and injector settings: copied from Stage F rows in the E300 / E331 operating region.
  - The 237-row check of the 04-15 sextupoles at the E331 fitted state was skipped (the block covers that region).
- Priors:
  - E331: FF quads at the 05-01 06:40 printout (sigma 3 %); sextupoles and correctors at the 04-15 readbacks, wide (~300 kG on S1EL / S2EL, ~0.05 kG.m on the correctors).
  - E300 / deployment: at the readbacks, 1 % on every magnet, 0.01 kG.m on the correctors.
- New fits: streak bounded +-10 % only.
- Deploy repo: Ryan adds the missing S8 readbacks (Q6E, SQ1, BC20 correctors, mover positions) himself.

## 11-05 21:14 BC20 block launched
- scripts/stageG_make_bc20_block.py -> twobunch-s2e-rl/data/bc20_2026-11-05 (3000 rows from 1362 of 1620 Stage F base rows: nested, linac_region controller, not held out; 405 injector points; Stage F's 451 beam dirs symlinked, so 0 Impact-T runs). Config = Stage F's with symmetricSextupoleStrengths False and save_beams_at [MFFF, XTCAVF]. scripts/stageG_bc20_run.sh, 110 workers, ~10 h.
- Checked in Tao before launch (one row, setLattice with the merged settings): all six sextupoles carry the row's values (asymmetry included), and the launch quads match (EPICS sign convention).

## 11-05 MFFF segment and back-tracking
- twobunch-s2e-rl worktree .worktrees/stageG_mfff (branch stageG-mfff from stageF-retrain):
  - scripts/export_mfff_spec.py -> configs/segment/segment_mfff_xtcavf.json: the golden MFFF -> XTCAVF spec, plus linear knob -> attribute maps read back from Tao (k1 = 6.505e-3 * Q5FFkG, 4.198e-3 * Q4FFkG / Q3FFkG; kick = -2.998e-3 * corrector kG.m, i.e. -0.1 kG.m / Brho at 10 GeV).
  - src/xtcav_segment/mfff.py: ff_segment(spec, knobs, direction), batched over rows. Backward = the elements reversed with negated lengths and kicks; drift-kick-drift is time-reversible, so forward(backward(x)) = x to 1e-13.
- Path length is real physics: back-tracking moves z by up to ~5.6 um per particle (corr 0.995 with x'^2 inside the quads), which changes sigma_z by up to a few % between MFFF and XTCAVF on large beams. So the FF quads have a small longitudinal effect too, now exact in the segment.
- Bmad validation (scripts/validate_mfff_backtrack.py, one row from each of xtcav23_full, injector_full, widebox, Stage F): back-track the saved full-resolution XTCAVF beam to MFFF, track it MFFF -> XTCAVF in Bmad with the row's full settings, and compare particle by particle. Worst |diff| / rms over the 6 coordinates: <= 1.8e-4 (pz; x, px, y, py 1e-6 to 1e-8). The Tao k1 / kick readbacks differ from the golden-energy maps by exactly the row's reference-energy ratio (up to 0.8 %), which is the expected convention (field-based physics is identical).
