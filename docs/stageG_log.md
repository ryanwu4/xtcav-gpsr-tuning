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

## 11-05 21:25-22:10 pool re-referenced, early model training, fit side, overnight chains
- Re-referenced pool (twobunch-s2e-rl stageG-mfff scripts/rereference_pool_mfff.py; GPU 1, ~3 min): processed/xtcav24g_mfff_pool_P4096_2026-11-05.h5, 23569 rows, 37 knobs.
  - Old rows carry 0 L/R asymmetry and the campaigns' fixed launch quads (all 9 campaigns: -63.764 / +42.500).
  - Scaler = the warm-start checkpoint's.
  - Drive sigma_z changes XTCAVF -> MFFF by a median 0.14 %, 99th percentile 4.5 %; one Stage G block row changes 8.7 %. The FF optics have a real second-order bunch-length effect, now exact in the segment.
  - Truth carried over: centroids back-tracked as one particle (+ cloud chromatic correction); spacing / sigma_z + the cloud's change. Fix: centroids for the zero-padded (density-less) clouds, 1031 witness and 18 drive rows. NaN counts now match the XTCAVF truth.
- Frame convention: every saved campaign beam is z-centred on its own charge-weighted mean (checked: 1e-14).
  - The forward model re-centres after the FF stretch.
  - The pool for the fine-tune (..._2026-11-05c.h5) is re-centred too: shift = charge-weighted mean path-length change, median 0.24 um, 99 % 4.1 um. The early model trains on the uncentred copy; internally consistent, and the fit's re-centring removes any constant.
- Block forward check (scripts in the scratchpad): the block's saved MFFF beams tracked forward in Cheetah reproduce its saved XTCAVF beams to <= 1e-4 of the rms, apart from a constant z offset (the per-plane centring). Rows losing particles to FF apertures between MFFF and XTCAVF (2 of 28: 23 and 73 particles) differ: the segment has no apertures, a small unmodelled loss.
- Early MFFF model (scripts/stageG_reframe_cnf.py + stageG_train_early.sh, GPU 1, 21:27):
  - c_b3w2f_ema reframed: the 7 FF inputs folded at their box centres, 5 zero columns. Surgery verified: observables within 1e-6 relative, the emittance 3e-4 (float32 rounding in a cancelling determinant; tolerance 1e-3 for the emittance).
  - 40 epochs, lr 5e-5 (assumption: the output plane changed, so longer and faster than the 2e-5 frame-preserving fine-tune). ~6 min / epoch, done ~01:30.
- Fit side (xtcav-gpsr-tuning 8bef074):
  - ForwardModel: MFFF bundles get the FF stretch, per-model ff_base / ff_sigma / ff_pull and a ridge ff_chi2 (in lambda_reach with the knob prior), then the z re-centring.
  - run_stageE_fit.S20: per-session S20 settings and priors (decisions above; E331 S3EL 10 %, L/R differences 150 kG, launch quads 5 % are my assumptions).
  - Models cnf_g_early / cnf_g_bc20 (+ cnf_g_smoke); paths.XTCAV_TWOBUNCH_ROOT selects the twobunch-s2e-rl tree.
  - Old-frame fits unchanged: stageF_gated_decomp on E331_F3b_fc reproduces 1.02 / 1.67 / 1.27 and every per-run value. A smoke fit (joint B, smoke bundle) runs end to end, ff pulls move and are saved.
  - stageF_probe_moments.py scores MFFF models through each probe row's FF stretch.
- Preprocess for MFFF (stageG-mfff 4af5ba3): sweep set xtcav24g_mfff (= the re-referenced frame exactly), DOWNSTREAM_OF["MFFF"], derived S*ER_dkG = right - left; the truth builder takes --treaty-point. Tested on the block's first 110 rows: frame identical, derived inputs exact.
- Merge (scripts/stageG_merge_bc20.py): pool + block, block group / pair ids offset. Roles: the original role map plus each block row's Stage F base-row role (the block shares Stage F's injector beams). Pinning every pool row instead trips the DataModule's group check, because the per-campaign split already lets a few groups span campaigns. Tested: the pool's train / val sets are identical to the early run's.
- Queues:
  - scripts/stageG_queue_early.sh (GPU 1, after the early training): export c_g_early_ema, probe moments, E331_G_early_vb10, then E300+E331_B_G_early_vb10.
  - scripts/stageG_after_block.sh (after the block, ~06:15): preprocess, truth, merge; after the early queue, fine-tune 20 epochs at lr 2e-5 (the C_B3 fine-tune recipe) -> c_g_bc20_ema; probe moments; E331_G_bc20_vb10, E300+E331_B_G_bc20_vb10; then the c_f bounded pair.
  - Queue F5 stopped 22:05 (it only waited to put that c_f pair on GPU 1, which the MFFF work preempts). F4 (GPU 0, c_f unbounded fits after c_f exports) is unchanged.

## 11-05 ~22:15 interview round 3 (Ryan) and the GPU plan
- E331 launch-quad priors widened to 10 % (today's 871 is then a 1-sigma departure); kept S3EL 10 % and the L/R differences 150 kG.
- FF aperture losses: accept and track (scripts/stageG_ff_losses.py). First 220 block rows: 97 % lose nothing between MFFF and XTCAVF, 1.8 % lose > 0.1 %, 0.5 % lose > 1 % (max 24 %). The losses sit in the +-1.5 mm mover-tail rows (and a few golden-region rows); the measured-region core rows, where the fits sit, lose none.
- From-scratch MFFF model: yes, preempting queue F4 on GPU 0. scripts/stageG_scratch.sh runs once the merged pool exists and c_f has exported (~08:40): MFFF scaler (stageG_scratch_norm.py; the warm-start scaler is XTCAVF's: x std 3x larger, x' 2x smaller than at MFFF), then 300 epochs at lr 1e-4 (the c_f recipe), export c_g_scratch_ema, probe moments and the bounded fits on GPU 0.
  - F4 stopped (it only waited for c_f). Its c_f unbounded pair moved to scripts/stageG_f4_after.sh, on GPU 1 after the block chain.
- Recipes kept: early model 40 epochs at 5e-5; BC20 fine-tune 20 epochs at 2e-5.

## 11-06 01:23 early MFFF model trained and scored
- Training (GPU 1, 21:28-01:23, 40 epochs at lr 5e-5): val loss 8.5 -> 3.06, paired delta 10.28 um (best epoch 38), old-campaign spacing MAE 2.98 um (MFFF truth). Exported as models/c_g_early_ema (01:24).
- Bmad probe moments (s2e_probe_E331_fc, 237 rows, at XTCAVF through each row's FF stretch), surrogate / Bmad:

| probe set | model | drive rms | witness rms | witness robust | witness core90 | spacing |
|---|---|---|---|---|---|---|
| fc | c_b3w2f_ema (control) | 0.97 | 0.61 | 0.65 | 0.62 | 0.97 |
| fc | c_g_early_ema | 1.01 | 0.73 | 0.81 | 0.77 | 0.97 |
| fc_reset | c_b3w2f_ema (control) | 0.94 | 0.65 | 0.68 | 0.67 | 1.01 |
| fc_reset | c_g_early_ema | 0.97 | 0.70 | 0.75 | 0.73 | 1.01 |
| frz | c_b3w2f_ema (control) | 1.03 | 0.70 | 0.71 | 0.70 | 0.97 |
| frz | c_g_early_ema | 1.09 | 0.86 | 0.88 | 0.87 | 0.98 |

- Reading: the witness is still short, 0.70-0.86x Bmad's length; better than the control by 0.05-0.16 in rms and 0.07-0.17 in robust width on all three probe sets, spacing unchanged, drive +0.03-0.06. Caveat: the early model is also 40 epochs past its warm start on the same rows, so the gain is not attributable to the plane alone (no XTCAVF-frame fine-tune control was run).

## 11-06 03:56 first bounded E331 fit on the early model; the five new inputs are untrained in it
- E331_G_early_vb10 (streak +-10 %, 147 min): image loss 0.2862. Old frame: 0.3087 bounded on the warm control (E331_F3b_fc_vb10), 0.3067 bounded on c_b3w2_ema (E331_F3b_vb10), 0.2911 unbounded on the control (E331_F3b_fc). veff ends at -0.070 (bound -0.10); the old bounded fits sit at -0.078 / -0.079.
- Where the push goes: the old bounded fits pull Q3FF -2.7 / -3.2 sigma. On the MFFF model the FF stretch takes little (Q5FF -1.1 sigma, Q4FF -0.7, Q3FF -0.6 at sigma 3 %, correctors <= 0.9 sigma); the sextupoles take it instead: S3EL -3.2 sigma (~ -1516 kG), S1EL -2.6 sigma (~ 630 kG), S2EL +1.3 sigma (~ -2795 kG).
- Problem: the fit moved all five new inputs in lockstep: S1ER_dkG / S2ER_dkG / S3ER_dkG -1.06 sigma each (~ -159 kG), Q19851 / Q19871 -0.85 sigma each. Cause: every row the early model trained on has dS = 0 and the campaigns' fixed launch quads (u = 0.5 exactly), so the five zero columns the reframe added received identical gradients. In c_g_early_ema's first layers they are five identical columns, 4-50 % of a typical column's norm: a bias the fit can move along one untrained direction. Checked in final_ema.ckpt (encoder.0, feas_head.0, t_full_head.0, latent_prior.*.0).
- Action (my call; Ryan asleep): run_stageE_fit.py --freeze-knobs (held at the session base row, recorded under session_priors.freeze_knobs). Stopped stageG_queue_early.sh in its joint fit (E300+E331_B_G_early_vb10, 10 min in; contaminated the same way) and replaced its tail with scripts/stageG_queue_early_fz.sh: E331_G_early_fz5_vb10 on GPU 1 with the five held, then the "queue done" line the after-block chain waits for. The early model's joint fit is dropped (the BC20 model's joint fit supersedes it; it can be re-queued). The probe moments are unaffected: the probe rows sit at dS = 0 and the fixed launch quads.
- c_g_bc20 / c_g_scratch train on the block, where these inputs vary independently, so their fits keep the five free.

## 11-06 06:28 early-model E331 refit with the five new inputs held
- E331_G_early_fz5_vb10 (146 min): image loss 0.2879 (free five: 0.2862). The untrained direction bought only 0.0017; the rest of the picture is unchanged.
- E331, streak bounded +-10 %:

| fit | model / frame | image loss | veff | largest pulls (sigma) |
|---|---|---|---|---|
| E331_F3b_fc | c_b3w2f_ema / XTCAVF, unbounded | 0.2911 | -0.396 | drive_fraction -2.2, Q3FF -1.6, L1 -1.3 |
| E331_F3b_fc_vb10 | c_b3w2f_ema / XTCAVF | 0.3087 | -0.079 | Q3FF -2.7, drive_fraction -2.1, Q4FF -1.2 |
| E331_F3b_vb10 | c_b3w2_ema / XTCAVF | 0.3067 | -0.078 | Q3FF -3.2, d2 avg_t -2.9, drive_fraction -2.1 |
| E331_G_early_fz5_vb10 | c_g_early_ema / MFFF, five held | 0.2879 | -0.070 | S3EL -2.9, S1EL -2.4, drive_fraction -1.9, L3 +1.7, L0B phase +1.5, S2EL +1.3 |

- FF stretch in the MFFF fit: Q5FF -1.1 sigma (-74.6 kG), Q4FF -0.7, Q3FF -0.6 (97.6 kG), correctors <= 0.9 sigma.
- Reading: with the streak held to +-10 %, the MFFF model fits E331 better than the old frame did with the streak free (0.288 vs 0.291), and 0.019-0.021 better than the old bounded fits. The push the old frame put on Q3FF now goes to the sextupoles: S1EL ~680 kG and S3EL ~-1480 kG, vs the 04-15 readbacks 1400 / -1150 (inside the early model's 300..2300 / -2000..-200 box, but S1EL is far below the block's measured region 1000-1700). Separation ratios per run are unchanged. The BC20 model, which has seen the measured sextupole region densely, is the test of whether that sextupole pull is real.

## 11-06 07:09 BC20 block done
- 3000 ok, 0 failed, 9.92 h wall (slower than planned, ~290 rows / h).
- FF aperture losses, MFFF -> XTCAVF (scripts/stageG_ff_losses.py, full block): 3 % of rows lose anything, 1.5 % > 0.1 %, 0.6 % > 1 %, max 28.5 %; mean 7.3e-4.
  - By region: measured-core rows (1920) mean 1.9e-6, 0.1 % of them > 0.1 %; measured with the mover tail (480) 1.0 % > 0.1 %; golden core (480) 3.7 %; golden with the mover tail (120) 16.7 %.
  - The rows the fits sit in lose essentially nothing; the losses are in the golden-sextupole rows, worst with the +-1.5 mm mover tail.

## 11-06 09:10-09:45 BC20 fine-tune, c_f done; probe moments of all four
- BC20 fine-tune (GPU 1, 07:11-09:10, 20 epochs at 2e-5 from c_g_early_ema on pool + block; block roles 2730 train / 270 val): val loss 3.97 -> 3.48, paired delta 9.96 um (best epoch 14), spacing MAE 4.0 -> 2.97 um. Exported models/c_g_bc20_ema.
  - The five new inputs are now distinct in its first layers (pairwise relative column difference 0.10-0.85 in encoder.0, 0.6-3.4 in t_full_head.0; feas_head.0 only 0.02-0.09). Their encoder columns stay small (0.03-0.05 vs a median 0.72).
- c_f (old XTCAVF frame, 300 epochs from scratch on the Stage F pool, 06:23 11-05 -> 09:41): val loss 2.36, paired delta 10.53 um (best epoch 173), old spacing MAE 2.51 um. Exported models/c_f_ema (09:41).
- Bmad probe moments, surrogate / Bmad (237 rows each; c_f scored by hand 09:42, GPU 0):

| probe set | model | drive rms | witness rms | witness robust | witness core90 | spacing |
|---|---|---|---|---|---|---|
| fc | c_b3w2f_ema (warm control) | 0.97 | 0.61 | 0.65 | 0.62 | 0.97 |
| fc | c_g_early_ema | 1.01 | 0.73 | 0.81 | 0.77 | 0.97 |
| fc | c_g_bc20_ema | 1.00 | 0.81 | 0.90 | 0.86 | 0.97 |
| fc | c_f_ema (scratch, XTCAVF) | 0.95 | 0.91 | 0.99 | 0.95 | 1.02 |
| fc_reset | c_b3w2f_ema | 0.94 | 0.65 | 0.68 | 0.67 | 1.01 |
| fc_reset | c_g_early_ema | 0.97 | 0.70 | 0.75 | 0.73 | 1.01 |
| fc_reset | c_g_bc20_ema | 0.97 | 0.76 | 0.83 | 0.80 | 1.01 |
| fc_reset | c_f_ema | 0.97 | 0.92 | 0.99 | 0.95 | 1.00 |
| frz | c_b3w2f_ema | 1.03 | 0.70 | 0.71 | 0.70 | 0.97 |
| frz | c_g_early_ema | 1.09 | 0.86 | 0.88 | 0.87 | 0.98 |
| frz | c_g_bc20_ema | 1.08 | 0.93 | 0.94 | 0.94 | 0.98 |
| frz | c_f_ema | 0.97 | 0.95 | 1.01 | 0.98 | 1.02 |

- Reading: the short witness is a property of the warm-start lineage, not of the output plane. Each further stretch of training on the C_B3 lineage lengthens it (0.61 -> 0.73 -> 0.81 on fc), and c_f, trained from scratch in the old frame, gets it within 5-9 % in rms and 1 % in robust width. So the from-scratch MFFF model (c_g_scratch, starting now on GPU 0) is the one to expect the witness right in the new frame; c_g_bc20 still carries 7-24 % of the bias.

## 11-06 09:49 per-campaign surrogate eval with c_f (scripts/stageF_eval_after_export.sh -> results/stageF/surrogate_eval_all.json)
- Per campaign (all rows; both models trained on part of each), c_b3w2f -> c_f: spacing MAE stageF 22.4 -> 9.4 um, widebox2 6.9 -> 4.8, widebox 4.2 -> 2.8, injector_cov 2.2 -> 1.5; witness sigma_z median relative error stageF 0.229 -> 0.123, widebox2 0.140 -> 0.085, injector_cov 0.070 -> 0.046; drive sigma_z stageF 0.132 -> 0.070; feasibility AUC widebox2 0.65 -> 0.99. Pair delta mixed (stageF 27.2 -> 21.9 um, injector_topup 2.2 -> 3.0); witness emittance about equal.
- The split tables (old / stageF val and test) list only the warm-lineage models: c_f has its own split, so it is scored per campaign only.
- Consistent with the probe moments: the from-scratch model is better almost everywhere.

## 11-06 10:48 BC20 model's bounded E331 fit; Bmad probe of it launched
- E331_G_bc20_vb10 (95 min, the five new inputs free): image loss 0.2882 (early, five held: 0.2879). veff -0.074. The sextupole pull persists on the model that has seen the measured region densely: S3EL -3.1 sigma (~ -1502 kG), S1EL -2.5 sigma (~ 665 kG), S2EL +0.8; drive_fraction -2.2. FF stretch Q5FF -1.0 sigma, Q4FF -0.4, Q3FF -0.3, correctors <= 0.5. New inputs: dS -0.7 / -0.7 / -1.2 sigma (S1ER ~558, S2ER ~-3057, S3ER ~-1679 kG), launch quads -0.76 / -0.74 sigma (-68.6 / 39.4 kG).
- The fitted S1EL (~665 kG) is below the block's measured region (1000-1700), where only the old campaigns cover it. So the model is extrapolating there, and whether the pull is real is a Bmad question.
- Bmad probe (my call, idle CPU): data/s2e_probe_E331_gb, the fitted and reset states of E331_G_bc20_vb10 at all 237 fitted-window steps (474 rows, 6 Impact-T beams, 100 workers). stageF_make_bmad_probe.py now handles MFFF fits: the BC20 block's config (independent L/R sextupoles, beams at MFFF + XTCAVF), S*ERkG = S*ELkG + S*ER_dkG, the fit's FF quads / correctors; reset also zeroes the FF pulls (reset rows = the E331 priors exactly, checked). run_stageE_fit.configure_from_fit restores --freeze-knobs. Scorer self-test on the MFFF fit (stageF_score_bmad_probe.py --selftest FIT): render() on the model's own beam reproduces forward_full exactly (0.0). Caveat: its spacing_cnf is sampled at MFFF and spacing_bmad read at XTCAVF (path-length difference < ~1 um).

## 11-06 11:22 queue changes (Ryan 11-06)
- From-scratch MFFF model cut to 200 epochs: the 300-epoch run was stopped at epoch 15 (val loss 9.4) and restarted with --epochs 200 (scripts/stageG_scratch200.sh, run dir trained/xtcav24g_mfff_scratch200_2026-11-06), so the cosine learning-rate schedule (T_max = epochs) anneals fully; stopping the old run at 200 would have left the rate at 25 % of its start. Ends about Sat 08:30. Its chain also scores the new Bmad probe (s2e_probe_E331_gb).
- GPU 1 reordered: the old-frame from-scratch model's two E331 fits first (streak free, then bounded), then its two joint fits (bounded, then free). scripts/stageG_gpu1_queue.sh waits for the running BC20 joint fit (pid 61343). stageG_after_block.sh's bash was killed (SIGKILL on the script only; checked first on a dummy that the child keeps running after its parent dies and the task ends), stageG_f4_after.sh stopped. Settings match the earlier free / bounded fits exactly.
- The early MFFF model's joint fit stays dropped.
- New plain-language status page: docs/stageG_status.md.

## 11-06 13:19 BC20 model's joint E300 + E331 fit, streak bounded (E300+E331_B_G_bc20_vb10, 150 min, variant B)
- Image loss 0.3372 (E300 0.6320, E331 0.2813). Same settings, older models: widebox model c_b3w2 (cnf_wide2) 0.3508 (0.6063 / 0.3024); warm-started control c_b3w2f 0.3520 (0.6013 / 0.3047). Streak-free versions of those two: 0.3367 (0.6098 / 0.2849) and 0.3404 (0.6075 / 0.2898).
- So with the streak bounded, the BC20 model reaches the old models' streak-free total, and its E331 term beats both streak-free fits. E300 is worse by ~0.025-0.03.
- E331 streak at -0.073 (bound 0.10), as in the E331-only fit (-0.074).
- The E331 state repeats the E331-only fit: S1EL -2.67 sigma (E331-only -2.45), S3EL -2.92 (-3.06), S2EL +0.85, drive_fraction -2.20, Q5FF -0.95 (-1.01), dS -0.65 / -0.59 / -1.13, launch quads -0.75 / -0.72. Fitting E300 alongside does not move it.
- E300 state: mild sextupole pulls (+0.87 / +0.61 / +0.33), S1EL x-offset +1.46, gun pulls -1.4 / -1.6 (similar to the control's joint fit), FF Q5FF -0.37, correctors YC1 / YC2 -0.5. Run 15673's L2 gain -0.26 (control -0.20).
- The E331 term (0.2813) is below the E331-only fit's (0.2882): variant B, not a like-for-like comparison.
- GPU 1 moved on to the old-frame from-scratch model's E331 fit, streak free (E331_F3b_f), at 13:19.

## 11-06 14:20 Bmad check of the BC20 model's E331 fit (data/s2e_probe_E331_gb/score.json): the sextupole pull is mostly not real
- 474 / 474 Bmad rows (fitted and reset states of E331_G_bc20_vb10, 237 steps each), scored with stageF_score_bmad_probe.py on CPU. Image distance to the measured images (TV, lower is better), all 12 streaked runs, rendered at each fit's own streak and at the nominal streak:

| State | Sextupoles S1 / S2 / S3 (kG) | Fit's streak | Bmad, fit's streak | Bmad, nominal streak | Surrogate, fit's streak | Surrogate vs Bmad |
|---|---|---|---|---|---|---|
| Old frame, reset (fc_reset) | 2089 / -3954 / -1088 (S2E golden) | -40 % | 1.26 | 1.29 | 1.14 | 0.44 |
| Old frame, fitted (fc, warm-started control, streak free) | ~2081 / -3958 / -1087 | -40 % | 0.88 | 1.24 | 0.71 | 0.60 |
| Old frame, fitted, frozen (frz) | ~2072 / -3975 / -1088 | -47 % | 0.91 | 1.36 | 0.71 | 0.63 |
| MFFF, reset (gb_reset) | 1400 / -3200 / -1150 (04-15 readbacks) | -7 % | 1.63 | 1.64 | 1.55 | 0.73 |
| MFFF, fitted (gb, BC20 model, streak bounded) | 665 / -2963 / -1502 (L), 558 / -3058 / -1679 (R) | -7 % | 1.27 | 1.29 | 0.70 | 1.13 |

- The surrogate says the BC20 fit cuts the image distance by 55 % (1.55 -> 0.70); Bmad says 22 % (1.63 -> 1.27). At the fitted state the surrogate and Bmad disagree more than either does with the data (1.13, vs 0.44-0.73 elsewhere). Bmad's bunch separation drops to 0.78x measured (surrogate 0.95x); Bmad's per-band widths go to 1.9x / 1.7x measured (surrogate 1.65x / 0.93x). Bunch lengths from the same beams: the BC20 model's witness is 0.61x Bmad's at the fitted state (0.76x at reset), drive 1.10x. So the fit went where the BC20 model is most wrong (S1EL ~665 kG, below its measured region 1000-1700).
- At (near) nominal streak, Bmad scores the golden reset, the old-frame fitted state and the BC20 fitted state about the same (1.24-1.29). So in Bmad the sextupole move only undoes the readback reset's deficit (1.64 -> 1.29); neither it nor the old frame's Q3FF move buys anything beyond the golden reset. Only the -40 % streak brings Bmad to ~0.9, as on 11-05. Bounding the streak in the MFFF frame has not removed Bmad's need for it.
- Bmad at the machine's own sextupoles (the 04-15 readbacks, which are also the "NOMINAL" rows of XTCAV_analysis/elog_entries/2bunch slice param strength scans.xlsx) matches E331 worse than Bmad at the S2E golden sextupoles (1.64 vs 1.29 at reset, nominal streak). The two reset rows also differ in the launch quads (LI19 851 / 871 at the readbacks -63.8 / 42.5 kG vs the old config's fixed values), the FF correctors (readbacks vs ~0) and symmetric vs independent L/R sextupoles, so the sextupoles are not isolated yet. The local elog has no 05-01 sextupole values (the 4/22-5/1 entries show sextupole scans during the run).
- The old-frame from-scratch model's moments on these beams are not usable: every row is outside its input box (trained around the golden sextupoles), so its spacing comes out negative.
- What this means: the MFFF fits' E331 image-loss gain over the old bounded fits (0.288 vs 0.307) is mostly the surrogate extrapolating, not a better machine state.

## 11-06 14:50 decision (Ryan): wait for the from-scratch MFFF model
- No Bmad isolation run and no constrained BC20 refit for now. The sextupole question waits for c_g_scratch (training ends about Sat 08:15).

## 11-06 14:54 the from-scratch MFFF model's two fits in parallel (Ryan)
- scripts/stageG_scratch200_after.sh replaces stageG_scratch200.sh's tail: it waits for the training (pid 85617), exports c_g_scratch_ema, scores the three Bmad probes, then runs the E331 fit on GPU 0 and the joint E300 + E331 fit on GPU 1 at the same time (the GPU 1 leg also waits for the GPU 1 queue's bash, pid 85812). Same settings as before. stageG_scratch200.sh's bash was SIGKILLed during training; the training kept running (checked).
- Both results expected about Sat 10:00-11:30 instead of ~13:30.
- Logging bug found: `echo "[$(date +%H:%M)] ... exit $?"` reports the date substitution's status, so every "exit 0" line in the queue scripts so far means nothing. No script used it for a decision, and every result was checked independently (score_full in the fit JSON, the restart line, Bmad row counts). The new script captures the status first.

## 11-06 14:55 old-frame from-scratch model's E331 fit, streak free (E331_F3b_f, cnf_f, 94 min)
- Image loss 0.2719, the best E331 fit so far (widebox model c_b3w2 0.2852, warm-started control 0.2911, BC20 MFFF model bounded 0.2882; old-frame bounded 0.307-0.309).
- Streak -46.5 % (control -39.6 %, widebox -39.7 %, control frozen -46.7 %). So the streak pull survives, slightly stronger, on the model whose witness length matches Bmad (0.91-0.95 rms, 0.99-1.01 robust). It is not the surrogate's short-witness bias, consistent with the 11-05 Bmad probes, which need the same streak.
- Largest pulls: drive_fraction -2.6, cathode truncation radius -2.0, L0B phase +1.8, Q3FF -1.7, gun phase -1.4, L1 energy -1.3, L0B energy -1.3. Sextupoles small.
- GPU 1 moved on to the same model's E331 fit, streak bounded (E331_F3b_f_vb10), at 14:55.

- 14:57: a second Claude Code instance (`claude --continue`, pid 165168) attached to this conversation; from its side the chain shells look stopped. They were not: they belong to the original instance (pid 2232972, tmux), which is still running them. The processes are fine: training (pid 85617), the GPU 1 queue (on E331_F3b_f_vb10, pid 164925) and stageG_scratch200_after.sh (pid 164759) all running.

## 11-06 16:28 old-frame from-scratch model's E331 fit, streak bounded (E331_F3b_f_vb10, cnf_f, 92 min)
- Image loss 0.3031 (widebox model 0.3067, warm-started control 0.3087, BC20 MFFF model 0.2882; the same model with the streak free 0.2719).
- Streak -8.9 %, near the +-10 % bound (the other bounded fits sat at -7.4 to -7.9 %).
- With the streak held, the fit leans on the source instead: drive_fraction -2.5, cathode truncation radius -2.2, cathode spot size -2.1, L0B energy -2.1, L1 energy -1.9, witness pulse delay -1.9, L0B phase +1.6, solenoid -1.6. Q3FF goes from -1.7 (streak free) to -0.2. Sextupoles small.
- Freeing the streak buys 0.031 on this model (0.3031 -> 0.2719), a little more than on the warm-started control (0.3087 -> 0.2911, 0.018) and the widebox model (0.3067 -> 0.2852, 0.022). All three old-frame models want the streak about 40-47 % down.
- GPU 1 moved on to the same model's joint E300 + E331 fit, streak bounded, at 16:28 (pid 217050). Training at epoch 49 (val loss 5.567), still on track for Sat ~07:30-08:15.

## 11-06 17:21 one GPU from Saturday morning (Ryan)
- Ryan: from Saturday morning every GPU job (training, state fits, probe scoring) runs on GPU 0 and GPU 1 stays free, until he says otherwise. Saturday's two fits run one after the other on GPU 0, E331 fit first. Each fit takes ~50 GB of the A100's 80 GB, so they cannot share the GPU.
- scripts/stageG_scratch200_onegpu.sh replaces stageG_scratch200_after.sh (stopped at 17:21 while it was still waiting for training; nothing had run). The fits and settings are unchanged, with CUDA_VISIBLE_DEVICES=0 set for the whole script. Started detached (setsid nohup, pid 271682, PPID 1, its own session), so it survives the Claude session. Same log file, results/stageF/logs/stageG_scratch200_after.log.
- Expected: E331 fit ~Sat 10:00-11:00, joint fit ~Sat 12:00-14:00 (was ~11:30 in parallel). Tonight's GPU 1 queue (the old-frame model's two joint fits) is unchanged and ends before morning.
- The status page's two CPU rows (conformal calibration set, 100 workers, and its reproduction check, both started 17:07) were written by Ryan's other Claude session for facet2-twobunch-conformal; this commit carried them. Box load ~106 on 128 cores since then, so tonight's fits (6 CPU workers each) may run a little slower.

## 11-06 18:56 old-frame from-scratch model's joint E300 + E331 fit, streak bounded (E300+E331_B_F3b_f_vb10, cnf_f, 147 min)
- Image loss 0.3423 (E300 0.5867, E331 0.2959). Same settings: BC20 MFFF model 0.3372 (0.632 / 0.281), widebox model 0.3508 (0.606 / 0.302), warm-started control 0.3520 (0.601 / 0.305); streak free, control 0.3404 (0.608 / 0.290) and widebox 0.3367.
- Its E300 part, 0.587, is the best E300 match of any joint fit so far (0.601-0.632 before). Its E331 part beats every other old-frame fit with the streak bounded. The BC20 model's lower total comes from E331, and the 14:20 Bmad check says that gain is mostly the surrogate extrapolating.
- E331 streak -9.0 %, near the bound again (as in the E331-only fit, -8.9 %).
- Largest pulls. E300: laser timing +2.1, L0B phase +2.0, gun phase -1.8, gun field -1.8, L3 energy +1.3. E331: about the same as its E331-only fit (drive_fraction -2.5, L0B energy -2.0, witness delay -2.0, L1 energy -2.0, truncation radius -1.9, cathode spot size -1.7).
- As with the other models, the joint fit's E331 part (0.296) comes out a little better than the E331-only fit (0.303).
- GPU 1 moved on to the same model's joint fit, streak free, at 18:56 (pid 331585), the last GPU 1 job. Expected ~21:00-22:00.
- 19:24: training epochs 71-74 took 378-419 s (6.3-7.0 min) against 6.0-6.3 min before the CPU conformal job (100 Impact-T workers at nice 10, load ~104 on 128 cores) started at 17:07. New estimates: training ends Sat ~09:00-09:45, from-scratch MFFF model's E331 fit ~11:00-12:30, its joint fit ~13:00-15:15.

## 11-07 19:50 server crash and resume plan
- The server went down Fri 11-06 between 21:26 (last training metrics write) and ~21:55, and rebooted Sat 10:53 onto kernel 7.0.0-42. That kernel has no NVIDIA module: only linux-modules-nvidia-595-open-7.0.0-31-generic is installed, and at 11:01 unattended-upgrade removed the 7.0.0-30 kernel and its module, which were running before. The 7.0.0-42 module also needs the 595.99.02 userspace driver (595.84 installed). Fix (sudo, Ryan): `sudo apt update && sudo apt install nvidia-driver-595-open linux-modules-nvidia-595-open-generic-hwe-24.04 && sudo modprobe nvidia && nvidia-smi`.
- Lost: the from-scratch MFFF training at epoch 92 of 200. last.ckpt (= best-epoch=091) holds the end of epoch 91 with optimizer and schedule (global step 32108, cosine last_epoch 92). Also lost: the old-frame from-scratch model's joint fit, streak free (E300+E331_B_F3b_f), ~2.5 h into a ~2.5-3 h run, with no result; and the waiting one-GPU chain.
- Ryan's choices: resume the training with a new train.py --resume option (facet2-twobunch-cnf branch train-resume, f201be4; the EMA restarts, about 3 epochs of memory at decay 0.999 and 349 steps per epoch); re-run the old-frame streak-free joint fit on GPU 0 alongside the training; leave the conformal job to its own session.
- The conformal session armed scripts/stageG_resume_after_crash.sh (detached, pid 87667, waiting for the driver). It runs the old-frame fit last instead of alongside. My kill of it was blocked by the permission check, so Ryan decides. The alternative is scripts/stageG_resume_parallel.sh: same guards and steps, old-frame fit alongside the training, run.json kept as run_before_resume.json. Not launched.

## 11-07 22:40 resumed after the driver fix
- Driver 595.99.02 installed and the box rebooted Sat ~22:20; both GPUs back, empty. Ryan: resume the Stage G runs, leave the conformal run to its own session (it resumed itself at 22:42).
- First start (22:39) failed at once: train.py --resume still refused to overwrite the run's run.json. Stopped the chain before its 3-min timer started the fit; fixed train.py to rewrite run.json when resuming (facet2-twobunch-cnf a24963e, 83 tests pass). The pre-crash run.json is kept as run_before_resume.json.
- Relaunched 22:40 (scripts/stageG_resume_parallel.sh, pid 43238). Lightning restored all states from last.ckpt; the resumed run logs to csv/version_1. It re-did epoch 92 at the same global step (32456) in 9.3 min (with startup, the old-frame fit and the conformal job sharing the box): val paired 8.36 µm vs 8.37 before the crash; val loss 4.03 vs 3.82 (the EMA restarted from the resumed weights and the batch order differs, so some offset is expected; check that it is back to ~3.8-3.9 within a few epochs).
- The old-frame model's streak-free joint fit started 22:43 alongside (GPU 0: training 19.6 GB, fit 48.4 GB; GPU 1 empty).
- 23:23: resumed epochs 92-95 val loss 4.03, 3.90, 3.85, 3.89 and paired 8.36, 8.50, 8.55, 8.59 µm, inside the pre-crash epochs 85-92 range (3.82-4.22, 8.04-9.08); the EMA offset at epoch 92 is gone. ~11 min per epoch with the old-frame fit on the same GPU (GPU 0 at 70 GB, 99 %), so the training ends ~1 h later than first estimated (Sun ~11:30-13:00).

## 11-08 04:26 old-frame from-scratch model, joint fit, streak free
- E300+E331_B_F3b_f (339 min on GPU 0 next to the training; 146.5 min for the bounded one alone): image loss 0.3178 (E300 0.578, E331 0.268); E300 fitted-window TV 0.667, E331 0.673, E331 held-out 0.731, separation model / measured 1.02. Streak veff_frac -0.477; L2 session +5.5 deg, L1 -1.3 deg; largest pull E331 drive_fraction -2.6 sigma; E300 drive pulse length +0.9 sigma (the warm-started control needs +3.4 sigma there).
- Lowest joint image loss so far and the best E300 of any joint fit. Against the same model with the streak bounded (0.3423): freeing the streak buys 0.025, mostly E331 (0.296 -> 0.268), E300 a little (0.587 -> 0.578), and the streak goes to -48 %, the same as its E331-only fit (-47 %). Against the warm-started control, streak free (0.3404, -38 %): 0.022 lower and without the E300 drive pulse-length pull. The Bmad probes put a streak pull of this size on the S2E, not the surrogate, so read the -48 % as model error, not a calibration.
- Running the fit beside the training was close to break-even: 32 training epochs (92-123, 10.6 min each) plus the fit in 340 min, against ~29 epochs plus the fit if run one after the other (fit 147 min, then 6.6 min / epoch). Training now alone on GPU 0, ~6.3-7 min per epoch; val loss 3.37 at epoch 123 (the cosine schedule taking it down from ~3.85 at 95).

## 11-08 11:51 from-scratch MFFF model trained and exported
- Training done 11:51 (200 epochs; crash at epoch 92, resumed 22:40 from the epoch 91 checkpoint). Last epoch: val loss 2.956, paired delta 8.22 µm, spacing MAE 5.14 µm; best checkpoint epoch 191, paired 7.57 µm. Exported models/c_g_scratch_ema (from final_ema.ckpt) at 11:51.
- Against the BC20 fine-tuned MFFF model (same role map, group split and seed; its processed file is the unsuffixed twin of the s file used here): paired delta 7.57 vs 9.96 µm, spacing MAE 5.14 vs 6.96 µm (CSV val_spacing_mae_um; not the 2.97 µm block measure quoted for it on 11-06). Val loss 2.96 vs 3.48, comparable only if the two processed files share their normalisation.
- Bmad-probe scores started 11:51; then the E331 fit (streak bounded) and the joint fit, all on GPU 0.

## 11-08 11:54 Bmad probes of the from-scratch MFFF model; its E331 fit started
- Probe moments, surrogate / Bmad (same 237-row probe sets as 11-06; gb = fitted and reset states of the BC20 model's E331 fit, MFFF frame):

| probe set | model | drive rms | witness rms | witness robust | witness core90 | spacing |
|---|---|---|---|---|---|---|
| fc | c_g_bc20_ema | 1.00 | 0.81 | 0.90 | 0.86 | 0.97 |
| fc | c_f_ema | 0.95 | 0.91 | 0.99 | 0.95 | 1.02 |
| fc | c_g_scratch_ema | 0.97 | 0.96 | 1.06 | 1.02 | 1.00 |
| fc_reset | c_g_scratch_ema | 0.97 | 0.90 | 0.94 | 0.92 | 1.00 |
| frz | c_g_bc20_ema | 1.08 | 0.93 | 0.94 | 0.94 | 0.98 |
| frz | c_f_ema | 0.97 | 0.95 | 1.01 | 0.98 | 1.02 |
| frz | c_g_scratch_ema | 0.98 | 0.99 | 1.07 | 1.05 | 1.01 |
| gb | c_g_bc20_ema | 1.09 | 0.61 | 0.63 | 0.61 | 1.09 |
| gb | c_g_scratch_ema | 1.13 | 1.00 | 1.08 | 1.04 | 1.01 |
| gb_reset | c_g_bc20_ema | 0.97 | 0.76 | 0.83 | 0.80 | 1.00 |
| gb_reset | c_g_scratch_ema | 1.01 | 0.96 | 1.05 | 1.01 | 1.00 |

- Reading: training from scratch fixes the short witness in the MFFF frame too, as c_f did in the old frame; the from-scratch MFFF model is within 4 % (rms) / 5 % (core90) of Bmad's witness length at the three fitted states and the BC20 fit's reset, robust width 5-8 % long. [Corrected 11-08 19:45: not on every set; at the control fit's reset (fc_reset, golden sextupoles) it is 0.90 rms / 0.92 core90, and at the from-scratch fit's own fitted state (gs, 16:52) 0.87 / 0.91; median over all seven probe states 0.96.] The one miss is the drive at the BC20 fit's sextupole-pulled state (+13 % rms), back to 1.01 at its reset. c_f on the gb set is meaningless (an XTCAVF model given MFFF states) and left out.
- E331 fit with the streak bounded (E331_G_scratch_vb10) started 11:54 on GPU 0 (50.9 GB); GPU 1 empty.

## 11-08 13:29 from-scratch MFFF model, E331 fit, streak bounded
- E331_G_scratch_vb10 (95 min): image loss 0.3223, the worst of the bounded E331 fits (BC20 model 0.2882, early MFFF model 0.2879, old-frame from-scratch model 0.3031, widebox 0.3067, warm-started control 0.3087). Fitted-window TV 0.814, held-out 0.866, separation model / measured 1.01. Streak -8.6 %, L2 session +5.2 deg, L1 -1.6 deg.
- Largest pulls: drive pulse length at the cathode (d2 sigma_t) -3.0 sigma, L2 energy offset -2.4, drive_fraction -2.3, L0AF phase +2.2, drive arrival (d2 avg_t) -2.0, S3ER dkG +1.7. The sextupoles stay near their readbacks (S3EL +0.8, S1EL -1.2; the BC20 model's fit pulled S3EL -3.1, S1EL -2.4).
- Reading: in the MFFF frame, the model whose bunch lengths match Bmad fits E331 worst (from-scratch 0.322 vs BC20 0.288 and early 0.288). The old frame does not show it (from-scratch 0.303 vs control 0.309), so it is not a general rule. With the Bmad check of 11-06 (Bmad itself at 1.27-1.64 image distance on these runs, the sextupole pull mostly not real), this points at the start-to-end model missing something for E331 that the earlier surrogates' short witness was partly absorbing. Without the sextupole pull the misfit moves into the injector (drive pulse length, L2 energy). Not checked in Bmad yet.
- Joint E300 + E331 fit (streak bounded) started 13:29 on GPU 0.
- 13:33 (Ryan: go ahead, the conformal job is done): Bmad probe of E331_G_scratch_vb10, data/s2e_probe_E331_gs (stageF_make_bmad_probe.py, points gs = fitted, gs_reset = reset; 474 rows, 7 Impact-T beams, 100 workers). Config identical to s2e_probe_E331_gb apart from name / output_dir; its reset rows differ from gb_reset only in the L1 / L2 phases (each fit's own session offsets). scripts/stageG_probe_gs.sh runs it, then scores it on CPU (stageF_score_bmad_probe.py) and the moments of c_g_scratch and c_g_bc20 on its beams; log results/stageF/logs/s2e_probe_E331_gs.log. The question: do the drive pulse-length / L2 energy / drive-fraction pulls improve the match in Bmad, or only in the surrogate?

## 11-08 15:59 from-scratch MFFF model, joint E300 + E331 fit, streak bounded; Stage G resume chain done
- E300+E331_B_G_scratch_vb10 (148 min): image loss 0.3713 (E300 0.649, E331 0.319), the worst joint fit with the streak bounded (BC20 model 0.3372 = 0.632 / 0.281, old-frame from-scratch 0.3423 = 0.587 / 0.296, widebox 0.3508, warm-started control 0.3520). E300 fitted-window TV 0.760 (BC20 0.743, old-frame 0.675).
- The E331 state repeats its E331-only fit: drive pulse length -3.0 sigma, L2 energy -2.4, drive_fraction -2.2, L0AF phase +2.1, S3ER dkG +1.7; streak -8.6 %. E300 state: MTE -1.6, gun phase -1.6, gun field -1.2, S2EL +1.2, laser timing +1.1 (BC20 joint: gun phase -1.6, laser timing +1.6, S1EL x-offset +1.5, gun field -1.4).
- So the from-scratch MFFF model, the one closest to Bmad in bunch length, fits both sessions worst, E300 included (0.649 vs 0.587-0.632). scripts/stageG_resume_parallel.sh finished 15:59; both GPUs idle.
- Bmad probe s2e_probe_E331_gs: 474 / 474 rows done 15:36 (2.0 h); scoring on CPU since 15:36.

## 11-08 16:52 Bmad check of the from-scratch MFFF model's E331 fit (data/s2e_probe_E331_gs/score.json): the fit's gain is almost all surrogate error
- 474 / 474 Bmad rows (fitted and reset states of E331_G_scratch_vb10, 237 steps each; 2.0 h on 100 workers), scored on CPU (76 min). Image distance to the measured images (TV, lower is better), medians over all 12 streaked runs, at the fit's streak (-8.6 %) and at the nominal streak; BC20 rows from 11-06 for comparison:

| State | Surrogate | Bmad, fit's streak | Bmad, nominal streak | Surrogate vs Bmad | Separation surrogate / Bmad vs measured | Witness band width surrogate / Bmad vs measured | Drive band width surrogate / Bmad vs measured |
|---|---|---|---|---|---|---|---|
| From-scratch MFFF, reset (gs_reset) | 1.55 | 1.56 | 1.59 | 0.64 | 1.35 / 1.41 | 1.80 / 1.56 | 0.95 / 1.10 |
| From-scratch MFFF, fitted (gs) | 0.80 | 1.50 | 1.54 | 1.35 | 0.95 / 0.73 | 1.78 / 3.19 | 0.95 / 1.87 |
| BC20, reset (gb_reset) | 1.55 | 1.63 | 1.64 | 0.73 | 1.26 / 1.34 | 1.89 / 1.50 | 0.91 / 1.05 |
| BC20, fitted (gb) | 0.70 | 1.27 | 1.29 | 1.13 | 0.95 / 0.78 | 1.65 / 1.90 | 0.93 / 1.69 |

- Surrogate: -48 % from reset to fitted; Bmad: -4 % (fitted better on 9 of 12 runs, worse on 16025, 16027, 16032). For the BC20 fit it was -55 % vs -22 %.
- At the reset state the from-scratch MFFF model is the closest emulator of Bmad yet (0.64 between them; separation 0.99x Bmad, spacing 1.00x), and both are ~1.55 from the data. So at the machine's readback state, the start-to-end model is as far from the E331 images as the surrogate is.
- The fit's injector pulls (drive pulse length -3.0 sigma, L2 energy -2.4, drive_fraction -2.2, L0AF phase +2.1) lengthen Bmad's witness to 69.7 µm rms (reset 39.5); the surrogate gives 0.87x of that (moments on the probe beams), and in the images Bmad's witness band is 3.2x the measured width (surrogate 1.8x). Bmad's separation drops to 0.73x measured (surrogate 0.95x). So, as with the BC20 fit's sextupole pull, the fit found a state where the surrogate is wrong in its favour.
- Bunch-length moments on these beams (surrogate / Bmad): from-scratch MFFF model, fitted: drive 1.02, witness 0.87 rms / 0.91 core90; reset: drive 1.01, witness 0.95 / 1.01. BC20 model, fitted: drive 0.84, witness 0.68; reset: 0.97, 0.76.
- Reading: neither MFFF fit finds a state that Bmad likes much better than its reset (best: the BC20 fitted state, 1.27). Since the from-scratch model tracks Bmad well at reset, the E331 misfit is mainly Bmad's (start-to-end model or its readback inputs), not the surrogate's. The open sextupole isolation run of 11-06 (readback vs golden sextupoles, launch quads, FF correctors, symmetric vs independent L/R) is the next Bmad question.

## 11-08 ~19:45 notebook write-up of Stages E-G (Ryan: E, F and G in full; four figure types; I curate the frames; verdict stated as the main finding, caveated)
- Draft lab-notebook/claude/drafts/2026-11-08_gpsr-stageEFG-e331-mfff.md; figures lab-notebook/images/2026-11-08_stageEFG_{scoreboard,gallery,bmad_check,bmad_images,witness_length}.png from scripts/stageEFG_notebook_figures.py (renders on GPU 0, cached in results/stageG/notebook/renders.npz; every rendered image error matches the fit's own score_full per-step value, e.g. 16022 step 15 0.532, 16029 step 14 0.941).
- Gallery frames: middle fitted step of E331 16022 (all models fit it well), E331 16029 (all fit it poorly) and E300 15673 (the main Stage D3 run, camera -90 deg slot, corrected-sign window step 13).
- Correction found while checking the draft: the 11:54 witness-length claim (entry above).

## 11-08 21:21 would the from-scratch MFFF model gain from more training? (Ryan's question; no new runs)
- Training curves (trained/xtcav24g_mfff_scratch200_2026-11-06, both csv versions): validation loss 3.42 mean over epochs 100-149 (falling 0.13 per 10 epochs), 3.00 over 150-199 (falling 0.03 per 10 epochs, the cosine schedule then near its 1e-6 floor). End: train loss 2.63, validation 2.95; witness NLL 0.175 / 0.197. Small gap, so not overfitting; the flat tail is the learning rate annealing out, not a ceiling. The paired-spacing metric moves 7.57 -> 8.22 µm over epochs 191-199 with the learning rate ~1e-6, so its flat tail is within its own epoch-to-epoch noise. Alone on GPU 0 an epoch takes 5.9 min (checkpoint times 153 -> 172).
- Coverage check (scripts/stageG_training_coverage.py): distance from each Bmad probe row to the nearest training row in the model's [0, 1] input frame. Validation-like reference: median 0.63, p90 1.13. Reset states of both MFFF fits: 0.70. Fitted states: 1.18 (BC20 fit) and 1.25 (from-scratch fit), beyond the reference p90, and in both the injector inputs (0.53 -> 0.59 / 0.75; distinct training injector settings sit 0.49 apart, p90 0.70) and the linac + FF inputs (0.43 -> 0.73 / 0.69).
- The from-scratch model's bunch-length error vs Bmad grows the same way: witness 4.7 % at reset -> 13.9 % at its own fitted state, drive 2.7 % -> 12.1 % at the BC20 fit's state. Spearman(distance, error) +0.34 to +0.52, except the witness at the BC20 state (-0.36; that state shortens the witness, where this model is right).
- Reading: a longer schedule would likely lower the validation numbers a little, but the fits fail where the training data is thin, which more epochs on the same table will not fix. More data where the fits go (the gb and gs probes already saved 948 MFFF-plane Bmad beams, but only 4 injector settings; the gs pull is mostly injector, which needs new Impact-T beams), or a fit penalty for leaving the data, are the levers. And a perfect copy of Bmad is still ~1.55 from the E331 images at the readback state. Not started; asked Ryan.
- Checked on the way: the probes ran the fits' own launch quads (merged_settings applies knobs over fixed_overrides), so the 11-08 Bmad checks stand.

## 11-08 21:28 would stronger fit regularization help? (Ryan's question; no new runs)
- Every Stage E-G fit runs at the Stage D2 reachability ridge, lambda_reach 1e-4 = lambda*/100 (configs/fit_stage*_15673.yaml), so a 3 sigma knob pull costs ~1e-3, about 0.3 % of the E331 image loss: the priors only break ties and the training box does the bounding. Stage D2 P4 ran the metrology prior lambda* 1e-2 once (E300 15673): image 0.71 -> 0.78, and the -5...-7 sigma FF-quad pulls vanished ("cheap compensations, not data-demanded").
- E331 fit pulls (fits' pulls / ff blocks), sum of pull^2 over 41 inputs (32 in the old frame): from-scratch MFFF 55.6 (4 beyond 2 sigma: drive pulse length -3.0, L2 energy -2.4, drive_fraction -2.3, L0AF +2.2), BC20 MFFF 42.0 (S3EL -3.1, S1EL -2.4, drive_fraction -2.2), early MFFF 44.1 (S3EL -3.2, S1EL -2.6, drive_fraction -2.0), old-frame from-scratch bounded 41.0 / free 32.7, control bounded-free 13.6.
- drive_fraction pulls -2.0...-2.7 sigma in all 7 E331 fits, across five models from three independent trainings (control lineage incl. early and BC20 MFFF; old-frame from scratch; MFFF from scratch) and both frames: likely real or common to the S2E (corrected 11-08 22:40: first written as "four models"). The other big pulls are model-specific (S1EL / S3EL only in the two related MFFF models, which Bmad says are mostly not real; the pulse length only in the from-scratch model, 4 % real in Bmad).
- Streak history: freeing the streak gave -40...-48 %; bounding it to +-10 % moved the compensation into sextupoles (BC20) or injector pulse length (from scratch). Tightening one input moves the pull to the next cheapest one.
- Reading: a stronger prior (lambda* or a scan) would likely make the fit's gain real in Bmad (for the from-scratch fit almost nothing real would be lost: Bmad 1.56 -> 1.50), but it cannot close the E331 gap: it holds the state near the readbacks, where Bmad is ~1.55 from the images. Its value is diagnostic (residual stays in the residual, not in fake knob moves). Targeted alternatives: a penalty on distance from the training rows, or one fit through two independent surrogates (from-scratch MFFF + BC20) so model-specific pulls cancel. Not started; asked Ryan.

## 11-08 22:00 image normalization, and how our fit differs from upstream GPSR (Ryan's questions; no new runs)
- Same normalization on both sides: measured targets and model images go through the same COM-centring op (screen.com_center_image), the same centre crop to the 160 x 300 grid and unit sum per image; the model renders each bunch with its charge times the surrogate's predicted transmission, so the drive / witness ratio survives normalization; same z-lobe split estimator. One asymmetry: the deployed preprocessing (median 3 x 3, hot pixels, every pixel below 35 counts zeroed, per shot) runs on the measured frames only. As a unit-sum fraction that cut is 5.2e-5 to 7.0e-5 (2.5-3.4x the mean pixel of the grid; median frames 5.0e5-6.8e5 counts).
- Size of that asymmetry (scripts/stageG_threshold_check.py, cached gallery and Bmad-check renders; hard cut on the mean image, so approximate): measured images keep 3.0-4.3 % of their mass in pixels below the cut level, surrogate and Bmad images 4.8-12 %. Applying the cut to the model changes its image error by -0.02 to +0.05 and its streak rms by 1-3 px (of 28-57). Small next to errors of 0.5-1.5.
- Un-normalized images (scripts/stageG_counts_by_step.py E331_16022): step-median frame counts 5.5e5-7.7e5 (std / mean 7 %), no trend over the scan, step-to-step correlation +0.24...+0.28 with the S20 toroids, +0.16 / +0.21 with the BC20 / BC14 BLEN. So absolute intensity would add little (one free camera gain per run needed anyway), and there is no compression-linked intensity change (no coherent-OTR sign) in this run. One run only.
- Upstream GPSR (gpsr/, roussel-ryan v0.3.0-3-gd62a5ea): process_images = optional median filter, threshold SUBTRACTED and clipped at 0 (triangle method on the mean image by default; ours zeroes pixels below a fixed level and keeps the rest), optional centring (off by default) and crop to 8 rms of the mean image, pooling, normalization "independent" (unit sum) or "max_intensity_image"; but LitGPSR / EntropyLitGPSR renormalize both images to unit sum inside the loss, so training is unit-sum per image like ours. Model images are never thresholded or centred (ours are centred, both sides). Loss mean |difference| over pixels (ours the sum, = TV; a constant factor that only rescales the prior weight); KL also offered. Screen: Cheetah KDE with a fixed bandwidth (ours KDE plus a fitted resolution blur). Optimizer Adam 1e-3, no prior on the beam (or an entropy term, MENT).
- The major difference is what is free. GPSR fits the beam itself (a neural-network particle generator) with the beamline known; we fit ~41 machine inputs through the surrogate, so the beam must be one the start-to-end model can make, which is why our fits stall at 0.5-0.9 while a GPSR fit would not. GPSR needs several downstream optics settings for one fixed beam; in the E331 scans the beam changes every step (L2 phase) and each step has one image (one TCAV sign), so a plain GPSR reconstruction is not possible from these data. Upstream's newest addition (ResNNTransform: a residual network on a base beam, frozen at zero first) is the natural hybrid: surrogate beam plus a learned correction. Not started; asked Ryan.

## 11-08 22:10 Ryan: GPU 1 reserved indefinitely; draft shortened; can the optimization scheme reduce the reward hacking? (no new runs)
- GPU 1 stays reserved for Ryan indefinitely (status page updated); every GPU job of mine goes on GPU 0.
- Draft rewritten (38 -> 21 KB): the reward hacking (surrogate -55 % / -48 %, Bmad -22 % / -4 %) leads, with Bmad as the measure of fit quality; the scoreboard axes now say "surrogate's image error" (figure script relabelled, figures regenerated on CPU from the cached renders).
- Current fit scheme (run_stageE_fit.py fit_multi): Adam, lr 0.04, cosine to 5 % over 120 iterations, all 237 steps every iteration (chunked), one restart, inputs tanh-bounded to the training box (delta = tanh(raw) x distance to the wall, raw from 0), ridge prior at lambda_reach 1e-4, flow base draws frozen per fit (16,384 particles per bunch), beam latent at its prior mean. No loss or state history is saved.
- Adam moves every input by ~lr per iteration whatever its gradient size, so in 120 iterations any input with a consistent gradient sign can cross its whole box (raw ~3, tanh 0.995). Box-wall check on the probe states (median over steps, within 10 % of a wall): BC20 fit 0, from-scratch fit 3 (L0AF phase 0.93, d1 pulse length 0.95, S3ER difference 0.92), prior states 0. So the from-scratch fit partly runs to the walls; the BC20 fit stops inside.
- Reading: with a converged fit, optimizer choice only changes the path, not the optimum; it helps against reward hacking only as implicit regularization (stopping before the fit gets far). The decisive cheap test is to save the state every ~10 iterations of one refit and Bmad-check a few of them: if Bmad's error bottoms out early while the surrogate's keeps falling, early stopping / lower lr / plain gradient descent in prior-sigma units help; if not, only objective changes (stronger prior, data-distance penalty, two-surrogate fits, Bmad-in-the-loop retraining) will. Asked Ryan.

## 11-08 22:26 how much would denser Bmad training data help? (Ryan's question; no new runs)
- scripts/stageG_density_scaling.py: subsample the from-scratch MFFF model's training table by group (1/16 ... all 25.3k rows) and track the median nearest-row distance in the model's [0, 1] inputs.
  - Held-out table rows: 0.72 -> 0.57 over 16x the rows, d_eff ~12 (doubling the rows shrinks it ~6 %; halving it needs ~3000x).
  - The MFFF fits' fitted states: 1.27 -> 1.18 (BC20 fit) and 1.27 -> 1.25 (from-scratch fit); prior states 0.70 at half and at all of the rows. More rows from the same design barely reach the states the fits use.
  - Injector inputs: 1451 distinct Impact-T injector beams, a median of 9 Bmad rows each (max 8984, the golden beam). Held-out table rows share their injector beam with some training row (distance 0 at full data), so the validation metrics never test a new injector setting. The E331 prior injector setting is 0.53 from the nearest training beam (typical spacing between training beams 0.49), the from-scratch fit's 0.75. Bmad-only rows cannot add injector settings; the from-scratch fit's pull is mostly injector.
- Correction to the 11-08 21:21 entry: within one probe state (across its 237 steps) the bunch-length error does not track the nearest-row distance (Spearman -0.25 ... +0.30), so the +0.34 ... +0.52 correlation there is mostly the prior-vs-fitted difference. The distance is a coarse marker of thin data, not a per-row error predictor. The draft now says so.
- The targeted BC20 block (3000 rows in the measured sextupole region) did cover that region, but the BC20 fit then moved below it (S1EL ~665 kG vs the block's 1000-1700): densifying a region moves the reward hacking out of it unless the fit is kept inside or the loop repeats.
- Reading: uniform densification buys little; targeted rows where the fits go (incl. new injector beams) fix the surrogate there, best inside a fit -> Bmad check -> retrain loop. The ceiling is Bmad itself (1.24-1.64 at the calibrated streak at every checked state): denser data makes the fits honest, not closer to the E331 images. Asked Ryan.

## 11-08 22:31 correction (Ryan: how would we know what a perfect-fit Bmad run scores? the readback mismatch is what the fit is for)
- Ryan is right. The "ceiling" in the 22:26 entry (Bmad 1.24-1.64 at the calibrated streak) is only Bmad at the prior states and at states a wrong surrogate picked, not Bmad's best over the fitted inputs; that best is unknown. A mismatch at the readback settings is the fit's starting point, not evidence that S2E cannot match: finding the inputs that close it is the fit's job (the L2 anchor was one such correction).
- Narrower claims that hold: in the MFFF frame the surrogate cannot yet steer the fit to a state Bmad likes; the only large move Bmad confirms is the -40 % streak (a measurement-chain scale, calibration checked), which hints at missing physics but does not prove it. The draft's Verdict and log bullet are rewritten that way ("whether any Bmad state matches E331 is still open"), and the 11-08 notebook Verdict "mainly the S2E's, not the surrogate's" is withdrawn.
- How to find out: a Bmad-truth recovery test on E331 (Bmad-made images of a known state a few sigma from the prior, fitted with the same pipeline, then Bmad-checked). Stage D2 P2 did this on E300 15673 (12 steps): image error 0.32 -> 0.16 against Bmad-made targets. Others: repeated fit -> Bmad check -> retrain rounds (each gives a Bmad-verified best-so-far), or Bmad in the loop over a reduced input set. Asked Ryan.

## 11-08 22:36 Ryan: fit with subsets of the inputs? (question; no new runs)
- Prior evidence that the images pin down far fewer directions than the fits vary: Stage D2 P4 (E300 15673, prior-scaled Jacobian SVD, cut 0.05 of the largest singular value) kept 7 of 33 directions; the only identifiable injector content was drive_fraction (+ marginal d2 delay); L2 energy 0.13, laser / gun / charge / L0B <= 0.04 leverage. On Bmad-made targets of a known state (D2 P2/P4 L-curve) the weak prior (1e-4) let unidentifiable inputs take spurious pulls (S2ELkG +2.5 sigma, Q3FF +1.8 sigma; MTE -3.0 sigma at every lambda), while the error in the 7 identified directions stayed 0.12-0.14.
- The Stage G fits vary 41 inputs (+ per-run L2 / L1 shifts and L2 gains, session offsets, streak, blur); the from-scratch fit's largest pulls (drive pulse length, L0AF phase, L2 energy) are exactly inputs D2 found unidentifiable. The control's fit with the per-run L2 freedom frozen scored the same in Bmad (0.91 vs 0.88).
- Proposed (asked Ryan): an E331 Jacobian SVD with the from-scratch MFFF model at the prior state (identifiability.jacobian_svd adapted to the 13-run fit; ~82 forwards, ~20-30 min on GPU 0), then fits restricted to the identified directions or to hand subsets, scored in Bmad; best combined with the Bmad-truth recovery test, where the true state is known.

## 11-08 23:20 identifiability study launched (Ryan 11-08 ~22:50: run it overnight and iterate for a day, half the box)
- Interview answers: queue order recovery tests first; restricted fits = identified directions (Jacobian SVD at the E331 prior state, 5 % cut, nuisances marginalized), all but the 13 injector inputs, all but injector + the six sextupole inputs; per-run L2 / L1 shifts and gains free; streak bounded +-10 %; truth states = the BC20 fit's fitted state (Bmad beams of data/s2e_probe_E331_gb) and a new 1-sigma draw of all 41 inputs (per-run settings from the from-scratch fit); Bmad checks at all 237 steps; autonomy for other cuts / subsets, stronger priors, a joint fit of the best variant, the two-surrogate fit.
- New code: run_stageE_fit.py --e331-targets DIR (known-answer targets; runs without a file are left out, so recovery fits have 12 runs), --subspace FILE WEIGHT (WEIGHT x |p - V V^T p|^2 on the 41 input pulls), --lambda-reach; scripts/stageG_e331_jacobian.py, stageG_truth_targets.py, stageG_truth_state.py, stageG_recovery_score.py, stageG_ident_{gpu,cpu}_queue.sh.
- Checks: truth targets A reproduce the gb probe's Bmad-vs-measured image errors to <= 0.004 on all 237 rows; a 2-iteration recovery fit with a test subspace and the recovery scorer run end to end; truth state B's probe manifest carries the drawn values (e.g. S3ER - S3EL 270.04 kG = 0.045 + 150 x 1.80).
- Jacobian timing: one forward of the 253 E331 rows takes 23 s on GPU 0; the full run (41 inputs, ~50 nuisance elements) ~45 min.
- First CPU start failed: FACET2-S2E's main checkout had been pulled to 88841b6 at 21:57 (not by me), whose experiment.py imports facet2_daq (not in bmad-qpad-dev). Its 0-target truth.json was deleted before the GPU queue could read it; the probes now run on a detached FACET2-S2E worktree at 361671f (twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f, beams/*.h5 copied in), the commit every earlier probe recorded. stageF_bmad_probe_run.sh takes FACET2_S2E_SRC for this; the CPU queue builds truth targets in a temporary directory and moves them in only when non-empty.

## 11-08 23:50 sensitivity of the E331 images at the prior state (scripts/stageG_e331_jacobian.py, 37.6 min on GPU 0)
- 253 rows (237 streaked + 16 TCAV-off), every 2nd pixel; 41 inputs at +-0.25 sigma, 50 nuisance elements (per-run L2 / L1 shifts and gains x 13, blur 4, spectrometer tweaks 3, energy scale, streak, two session offsets).
- With the nuisances marginalized, relative singular values 1, 0.51, 0.45, 0.41, 0.31, 0.24, 0.19, 0.14, 0.12, 0.10, 0.086, 0.083, 0.071, 0.069, 0.065, ...: 16 directions at the 5 % cut (10 at 10 %, 27 at 2 %). Plain (no marginalization): 12 / 7 / 18. Stage D2 (one E300 run, 33 parameters): 7.
- Leverage in the 16 directions (1 = most): BC20 sextupole movers lead (S2ER_x 1.00, S2EL_x 0.50, S1ER_x 0.42, S1EL_x 0.25, S2EL_y 0.25, S2ER_y 0.23, S1EL_y 0.21, S1ER_y 0.19), then YC1FF 0.50, S2EL 0.41, drive_fraction 0.30, S1EL 0.27, S2ER / S1ER differences 0.23 / 0.17, witness pulse length 0.19, YC2FF 0.15, L3 energy 0.14, drive pulse length 0.12, L2 energy 0.11, XC3FF 0.11, launch quads 0.09-0.10. Essentially unseen (<= 0.05): charge, MTE, spot size, truncation radius, L0AF phase (0.01), gun phase and amplitude, laser timing, solenoid, L0B, L1 energy, S3EL / S3ER difference, the FF quads (after marginalization; plain 0.07-0.24) and the cathode delay.
- So the from-scratch fit's largest pulls sit in weakly seen or unseen inputs: L0AF phase +2.2 sigma (leverage 0.01), drive pulse length -3.0 (0.12), L2 energy -2.4 (0.11); only drive_fraction (-2.2, 0.30) is well seen. Caveat: a linearization at the prior; the fits move several sigma.
- Queue: recovery A full fit started 23:49; the tB Bmad probe has 57 of 237 rows done, none failed.

## 11-09 02:10 recovery A fails, and the surrogate itself prefers the wrong state (E331_R_gb_full, 97 min on GPU 0; scripts/stageG_truth_loss.py)
- Known-answer test A: Bmad images of the BC20 fit's fitted state (237 targets, the 12 streaked runs) fitted with the from-scratch MFFF model's streak-bounded E331 setup, all 41 inputs free. Fit image loss 0.2854 (the real-data fit: 0.3223 against the measured images).
- The fit does not recover the state: input-pull error rms 1.50 against a truth rms of 1.01 (staying at the prior would score 1.01). Inside the 16 identified directions 1.29 (truth 1.08), outside 1.62. By group: sextupole strengths 2.53 (S3EL true -3.06 -> fitted +0.77, S2EL +0.79 -> +3.72, S1EL -2.45 -> +0.31), linac and other 1.84 (L0B phase +1.43 -> -1.62, L2 energy +0.28 -> +2.28), injector 1.24 (L0AF +0.11 -> +2.24), final focus 0.89, movers 0.71. Per-run L2 shifts 0.58 deg rms, gains 0.11, L1 shifts 0.83 deg; streak +0.04.
- Why: the fit's own image loss (from-scratch surrogate vs the Bmad-made targets) on the straight line from the true state to the fitted state is 0.582 (true), 0.512, 0.415, 0.328, 0.2854 (fitted, reproducing the fit). It falls all the way: the optimizer did not stop short of a better minimum, the surrogate's minimum is in the wrong place. Optimizer changes (learning rate, stochasticity, restarts) cannot fix this fit.
- The surrogate's error at a true state, in the fit's own metric (image loss against Bmad's own images, mask and step weights as fitted). The true state is put into the fitting model exactly: its physical inputs match the Bmad probe's manifest to 0 at 40 checked rows.

  | Surrogate | Truth A (BC20 fit's state) | Truth B (1-sigma draw, pull rms 0.88) | At the from-scratch fit's recovered A state |
  |---|---|---|---|
  | From-scratch MFFF model | 0.582 | 0.312 | 0.285 |
  | BC20 fine-tuned MFFF model | 0.484 | 0.278 | 0.587 |

  Even at a typical 1-sigma state the surrogates' error against Bmad (0.28-0.31) is as large as the real-data fit's whole residual against the measured images (0.32). Image-loss differences of a few 0.01 between fits are below the surrogates' own error, and the residual on real data cannot be read as an S2E-vs-machine mismatch.
- The two surrogates' errors are partly model-specific: the state the from-scratch fit picked scores 0.587 in the BC20 model (vs 0.484 at the truth). A two-surrogate fit (both surrogates, shared inputs, mean image loss) would not have picked it; the mean still favours it over truth A (0.436 vs 0.533), so the test is whether the joint minimum lands closer to the truth. Implemented as run_stageE_fit.py --model2 (all three MFFF models share the input box; checked); recovery B is the fair test.
- Caveat: state A is where the BC20 model's fit went (S1EL ~665 kG, below the BC20 block), thin data for both models; B is the typical case.
- CPU queue rewritten (the old one was idle, waiting): it polls a priority list every 5 min, the real-data Bmad checks first, then Bmad at each recovery fit's recovered state scored against the known-answer images (is a wrong recovered state also wrong in Bmad?). Started 01:40 with the recovery A check (4 Impact-T beams, then 60 workers).

## 11-09 08:20 the identified-directions fit is real in Bmad; full fits are not (overnight results, logged late)
- Real data, Bmad checks (median image distance to the measured images over 237 steps, fit's streak; lower is better): prior (reset) state 1.56, from-scratch full fit 1.50, BC20 full fit 1.27, **identified-directions fit (E331_G_scratch_sub05, 16 directions, 5 % cut) 1.00**. Its fit loss is higher (0.3805 vs 0.3223 for the full fit), but the surrogate's claim (0.95) matches Bmad (1.00), and surrogate vs Bmad stays at the reset level (0.59 vs 0.64; full fit 1.35). Pulls are small (rms 0.31, max 1.13, YC1FF). Best bounded-streak Bmad match so far (the old-frame streak-free state reached 0.88 only at -40 % streak).
  - How it gains: separation Bmad / measured 0.96 (reset 1.41, full fit 0.73). Cost: the witness gets long in Bmad, rms 107 um (reset 39.5, full fit 69.7), witness band 2.1x measured (reset 1.6, full fit 3.2); surrogate / Bmad witness 0.94, drive 0.97, spacing 0.99.
- Cross-model check on real data (each fitted state's image loss in both MFFF surrogates): from-scratch full fit 0.322 own / 0.499 in BC20; BC20 full fit 0.288 own / 0.472 in from-scratch; identified-directions fit 0.3805 / 0.3801. The two surrogates disagree by 0.18 at both full fits and agree at the restricted one.
- Recovery A full fit, Bmad check: Bmad at the recovered state vs the known-answer images 1.47 (surrogate claims 0.65); Bmad at the prior state 1.63 (crossscore, scripts/stageG_bmad_crossscore.py); the true machine inputs through the recovered per-run settings and streak 0.20 (the per-run part of the error is small). So the surrogate's 58 % gain is 10 % in Bmad.
- Recovery A, identified directions (113 min): pull error rms 1.06 (truth 1.01; prior 1.01), but Bmad at its state vs the known-answer images 1.13 (prior 1.63), surrogate 1.14, surrogate vs Bmad 0.59: it gets most of the way in image terms through directions the images see, and the surrogate is honest there. Surrogate loss truth 0.582 / fitted 0.510 (from-scratch, still prefers the fit), BC20 model 0.484 / 0.490 (prefers the truth slightly). Streak error +0.156 (hits the +10 % wall from truth -7 %), per-run gain error 0.29: the restricted fit pushes the leftover into the per-run and streak freedoms.
- Recovery B full (105 min): fails like A. Pull error rms 1.14 (truth 0.88); fit loss 0.178; surrogate loss on the line truth -> fit 0.312 -> 0.226 -> 0.178. **The BC20 model also prefers the fitted state (truth 0.278, fit 0.249)**, so for B the two-surrogate mean prefers the wrong state too (0.295 vs 0.213): the two-surrogate fit is less promising than the 02:10 entry suggested. Bmad check running (probe since 07:12).
- Status 08:20: GPU 0 recovery B identified-directions fit (since 07:01); CPU recovery B full Bmad probe. Follow-up queues started 03:24 (scripts/stageG_ident_{gpu,cpu}_queue2.sh: line evaluations beside the first queue; after it, two-surrogate recovery B, prior 1e-2 / 1e-3 on recovery B, two-surrogate real data, two-surrogate recovery A).

## 11-09 09:15 recovery B identified directions; new queue order and retraining (Ryan)
- Recovery B, identified directions (104 min): pull error rms 0.88 = truth rms 0.88 (no closer than the prior), inside the 16 directions 0.66 (truth 0.65), per-run L2 0.29 deg, gain 0.075, streak -0.008; fit loss 0.302 vs the surrogate's 0.312 at the truth. Bmad check queued.
- Ryan 11-09 ~08:40: order = real-data hand subsets, then the identified-direction cuts (10 %, 2 %) and a joint E300 + E331 restricted fit, then retraining, then the recovery hand subsets, stronger priors and two-surrogate fits. Retraining: fine-tune the from-scratch MFFF model (~30 epochs, same recipe) on the pool + BC20 block + every Bmad probe row with MFFF beams except the two known-answer states (kept out so the recovery tests stay valid), unweighted; then test the new model on both truths, recovery A / B full, the real-data full and identified-directions fits, Bmad-checked. Notebook draft for this study once the cut fits are Bmad-checked.
- Correction: the joint fits so far (variant B) give each day its own machine state and share only the blur; the status page called that one shared state. Ryan 11-09: the restricted joint fit uses one shared state (variant A: charge, laser delay, pulse lengths and FF settings per day), restricted to the directions E300 + E331 images see together (sensitivity redone on both).
- The fixed-order queues were stopped 08:47 (the noinj fit and the recovery B full scoring they had started keep running); scripts/stageG_jobqueue_{gpu,cpu}.sh now read their job lists from results/stageG/queue/ before every job, so the order can change without restarting them.
- Slip: a dry run of the new queue's line parsing (eval) ran one stageG_truth_loss.py command from the job list in my shell; it failed at import before touching a GPU (GPU 1 confirmed empty).

## 11-09 12:15 recovery B in Bmad; joint E300 + E331 sensitivity; retraining set up
- Recovery B, Bmad checks (median image distance to the known-answer images): Bmad at the prior state 1.63 (crossscore, the recovery fit's session-level settings kept); full fit 0.75 (surrogate claims 0.375); identified-directions fit 0.80 (surrogate 0.685); the true inputs through the full fit's per-run settings and streak 0.11. Unlike A, the full fit on B gains for real in Bmad (1.63 -> 0.75) while its inputs move away from the truth (pull error 1.14 vs 0.88): the images are matched through directions they barely see. The restricted fit matches about as well (0.80) and its surrogate is honest there; neither recovers the inputs.
  - Caveat: the "prior state" baselines (A 1.63, B 1.63) keep the recovery fit's session offsets, streak and blur (stageF_make_bmad_probe.reset), so they are where the fit started in machine inputs and per-run settings only.
- Real data, injector frozen (E331_G_scratch_noinj, 28 inputs free, 112 min): fit loss 0.3242 (full 0.3223), pull rms 0.93 (L2 energy -2.4, S3ER +1.65, S2ER_y +1.6, S1ER_y -1.5); streak -9 %. Bmad check running.
- Joint E300 + E331 sensitivity at the prior state (scripts/stageG_joint_jacobian.py, 28 min on GPU 0 beside a fit; variant A coordinates: 41 E331 input pulls + E300's 4 session knobs and 7 FF settings; the E331 Gram reused, its eigenvalues reproduced to 4e-14): 20 identified directions at the 5 % cut (E331 alone, same reference: 15-16), 11 at 10 %, 32 at 2 %. E300 adds little: its pulse lengths (leverage 0.10-0.12), more drive fraction (+0.11) and BC20 mover y content (+0.05); its FF settings ~0 (1 % priors). Subspace files subspace_joint_scratch_prior_cut*.json; run_stageE_fit --subspace takes them (subspace_pulls); smoke-tested.
- Retraining set up (pipeline mapped by a subagent, checked): preprocess the finished MFFF probes (truth B left out) with the BC20 block's flags, truth table, scripts/stageG_merge_probes.py appends them to the 26,569-row table: base rows keep c_g_scratch's exact split (checked on a test merge: 24,828 of 24,828 same role), probe rows pinned to train (3 injector beams per probe; the two reset points share beams), the BC20 fit's fitted point (truth A) held out (role test, holdout). Fine-tune with the BC20 fine-tune's recipe (lr 2e-5, cosine, --init-ckpt c_g_scratch final_ema; the checkpoint's scaler is kept), 30 epochs (~3.2 h), bundle c_g_probe_ema (config fit_stageG_probe_15673.yaml). Test prep on 2 probes (711 rows) took ~1 min, so the prep runs right before training and includes every probe finished by then. Assumption: "same recipe" = the fine-tune lr 2e-5, not the from-scratch 1e-4.
- Also: scripts/stageG_extract_e331.py writes a joint fit's E331 half as an E331-only fit JSON for the Bmad tools (checked on the variant B joint fit and a variant A smoke); the variant B joint fit's E331 half is queued for a Bmad check at the end of the CPU list.

## 11-09 13:00 hand subsets on real data
- Injector + sextupole strengths frozen (E331_G_scratch_noinjsext, 22 inputs free, 118 min): fit loss 0.3276 (injector frozen 0.3242, full 0.3223). Bmad check queued.
- Injector frozen, Bmad check (median image distance to the measured images): Bmad 1.28, surrogate claims 0.81, surrogate vs Bmad 1.08. Between the full fit (1.50; surrogate vs Bmad 1.35) and the identified-directions fit (1.00; 0.59). Freezing the injector keeps Bmad's witness near the prior (45.8 um rms; prior 39.5, full fit 69.7, identified directions 107), but half the claimed gain is still surrogate error (the fit leans on L2 energy -2.4 sigma and the BC20 sextupole differences / movers).

## 11-09 14:40 10 % cut on real data
- Identified directions at the 10 % cut (E331_G_scratch_sub10, 10 directions, 111 min): fit loss 0.4445 (5 % cut, 16 directions: 0.3805; full: 0.3223), pull rms 0.17 over all 41 inputs incl. the FF settings (max 0.63, drive fraction; 5 % cut 0.31 / 1.13, YC1FF). Bmad check next on the CPU (after the injector + sextupoles frozen probe's scoring). 2 % cut (27 directions) running on GPU 0 since 14:30. (Corrected 14:55: first written as 11 and 32, the joint E300 + E331 counts.)
- 14:50 injector + sextupole strengths frozen, Bmad check (median image distance to the measured images): Bmad 1.30, surrogate claims 0.82, surrogate vs Bmad 1.11; separation Bmad / measured 0.95; Bmad witness 45.5 um rms (prior 39.5). Same as the injector alone frozen (1.28 / 0.81 / 1.08): freezing the sextupole strengths as well changes nothing in Bmad, so the leftover overclaim sits in the 22 inputs still free (L2 / L3 energy, the sextupole movers, BC20 launch quads, FF settings). Only the identified-directions fit (1.00 / 0.95 / 0.59) gets an honest surrogate on real data so far. 10 % cut probe started 14:50.
- Notebook figure script for the identifiability write-up: scripts/stageG_ident_notebook_figures.py (render: measured / surrogate / Bmad images at two steps for the full and identified-directions fits, on GPU 0 beside the fit, ~2 GB; figures: sensitivity spectrum and leverage, real-data and recovery Bmad-check charts; rows fill in as the checks land).
- 15:10 which inputs the restricted fits leave free (Ryan asked): the identified-directions fits move only along the kept directions (W = 30: the 10 % and 5 % fits end 0.0015 sigma outside their subspace, so effectively hard); per-run settings, streak, blur and session offsets stay free. Freedom of each input = diag(V V^T) over the kept directions (0 = frozen, 1 = moves on its own; sums to the number of directions). >= 0.5: 8 inputs at 10 %, 18 at 5 %, 28 at 2 %; < 0.1: 21 / 17 / 9. L2 energy 0.07 / 0.24 / 0.35 (the full fit's -2.4 sigma move is mostly closed off). Correction: the sensitivity script's "leverage" (stageG_e331_jacobian.py: sqrt(sum_k s_k^2 V_ik^2) / max) is image sensitivity, not freedom; the first version of the figure's right panel called it "share of the input inside the 16 directions" (not shared). The panel now shows the freedom at the three cuts.
- 15:35 why the linac inputs come out frozen (Ryan asked; from the saved Gram, CPU, seconds): the L1 / L2 phases are not among the 41 inputs; they are the session offsets + per-run shifts and scan gains, free in every restricted fit, and the most strongly seen parameters (images move 0.74x / 0.62x YC1FF's 1-sigma response per degree of session L2 / L1 phase; per prior width, L2 2 deg / L1 5 deg, ~1.5x / ~3x). The frozen linac inputs are the energy-gain offsets (priors L1 0.6 MeV, L2 8 MeV, L3 11 MeV, ~0.2-0.3 % of each linac's gain) and L0B: 1 sigma of L1 energy looks like -0.04 deg of L1 phase (R^2 0.81), L0B phase 1 sigma like +0.07 deg of L1 phase (0.87); L2 / L3 energy 1 sigma like a -0.8 / -1.0 % Q2FF strength tweak (dtr, R^2 ~0.4) plus ~0.1 deg of L2 phase; all nuisances together absorb 95 % (L1), 87 % (L2, L3), 94 % (L0B phase) of their image effect. Holding nuisances fixed does not make them identified either (5 % cut freedom: L2 0.24 -> 0.26 with the quad tweaks fixed, 0.17 with every nuisance fixed; L3 0.39 / 0.38 / 0.24). Linearization at the prior state.
