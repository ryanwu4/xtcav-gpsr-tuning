# Stage G status (kept current; the history is in stageG_log.md)

Last updated: 11-10 15:30

Server crash Fri 11-06 ~21:20; no GPU driver after the Sat 10:53 reboot; driver 595.99.02 installed and the box rebooted Sat ~22:20 (both GPUs back). Stage G resumed Sat 22:40.

GPU rule (Ryan 11-06, made permanent 11-08): every GPU job (training, fits, probe scoring) runs on GPU 0; GPU 1 is reserved for Ryan indefinitely.

## Models

| Plain name | Bundle | Output plane | How trained | State |
|---|---|---|---|---|
| Warm-started control | c_b3w2f_ema | XTCAVF | old lineage, fine-tuned | done |
| Old-frame from-scratch model | c_f_ema | XTCAVF | from scratch, 300 epochs | done 11-06 09:41 |
| Early MFFF model | c_g_early_ema | MFFF | warm-started from the control, 40 epochs | done 11-06 01:24 |
| BC20 fine-tuned MFFF model | c_g_bc20_ema | MFFF | early MFFF model + 20 epochs with the BC20 block | done 11-06 09:10 |
| From-scratch MFFF model | c_g_scratch_ema | MFFF | from scratch, 200 epochs, pool + BC20 block | done Sun 11:51 (crash at epoch 92, resumed Sat 22:40 from the epoch 91 checkpoint); val paired 7.57 µm at best (epoch 191), spacing MAE 5.1 µm (BC20 model 9.96 / 7.0 on the same validation rows) |

## Identifiability study (Ryan 11-08 ~22:50; overnight + next day, autonomous; GPU 0 and <= 64 CPU cores, GPU 1 reserved)

Question: do the E331 images pin down fewer machine inputs than the fits vary (41), so the extra freedom is where the fits reward-hack? Ryan's choices: recovery tests first; restricted versions = identified directions (sensitivity analysis, 5 % cut), all but the injector, all but injector + sextupoles; per-run freedoms stay free; streak bounded +-10 %; known-answer states = the BC20 fit's state and a new random 1-sigma state; Bmad checks on all 237 steps; on my own I may also try other cuts / subsets, stronger priors, a joint fit of the best variant and the two-surrogate fit.

| Queue | Job | Tag | State |
|---|---|---|---|
| GPU 0 | Known-answer targets A (Bmad images at the BC20 fit's state) | results/stageG/truth/gb | done 23:05 (237 targets; reproduce the probe's Bmad image errors to <= 0.004) |
| GPU 0 | Sensitivity of the E331 images at the prior state | results/stageG/identifiability/E331_scratch_prior | done 23:49: 16 identified directions (5 % cut), led by the BC20 sextupole movers, YC1FF, S2EL, drive fraction; most injector inputs unseen (log 23:50) |
| GPU 0 | Recovery A, full fit | E331_R_gb_full | done 01:27 (97 min): fails, pull error rms 1.50 vs truth 1.01; the surrogate's loss is 0.582 at the truth and 0.285 at the fitted state, so the surrogate itself prefers the wrong state (log 02:10) |
| CPU / GPU 0 | Surrogate image loss at the true states (fit metric, vs Bmad's own images) | stageG_truth_loss.py | done 02:05: from-scratch model 0.582 (A) / 0.312 (B), BC20 model 0.484 / 0.278; the from-scratch fit's recovered A state scores 0.587 in the BC20 model |
| GPU 0 | Real-data identified-directions fit | E331_G_scratch_sub05 | done 03:21 (112 min): fit loss 0.3805; **Bmad vs measured 1.00** (reset 1.56, full fit 1.50, BC20 fit 1.27), surrogate agrees with Bmad; witness long in Bmad (107 um rms) (log 08:20) |
| GPU 0 | Recovery A, identified directions | E331_R_gb_sub05 | done 05:15: pull error 1.06 (truth 1.01), Bmad vs known-answer images 1.13 (prior 1.63, full fit 1.47) |
| GPU 0 | Recovery B, full | E331_R_tB_full | done 07:01: fails, pull error 1.14 (truth 0.88); both surrogates prefer the fitted state over the truth ; Bmad vs known-answer images 0.75 (prior 1.63; surrogate claims 0.375) |
| GPU 0 | Recovery B, identified directions | E331_R_tB_sub05 | done 08:45: pull error 0.88 (= truth); Bmad 0.80, surrogate 0.685 (honest) |
| GPU 0 | Real data, injector frozen | E331_G_scratch_noinj | done 10:39: fit loss 0.3242 (full 0.3223); Bmad vs measured 1.28 (surrogate claims 0.81; full fit 1.50, identified directions 1.00) |
| GPU 0 | Real data, injector + sextupole strengths frozen | E331_G_scratch_noinjsext | done 12:38: fit loss 0.3276; Bmad vs measured 1.30 (surrogate claims 0.82), no better than the injector alone frozen |
| GPU 0 | Real data, identified directions, 10 % cut (10 directions) | E331_G_scratch_sub10 | done 14:30 (111 min): fit loss 0.4445 (5 % cut 0.3805, full 0.3223), pull rms 0.17; **Bmad vs measured 1.14** (surrogate claims 1.11, surrogate vs Bmad 0.58: honest); witness 111 um rms in Bmad |
| GPU 0 | Real data, identified directions, 2 % cut (27 directions) | E331_G_scratch_sub02 | done 16:20 (108 min): fit loss 0.4156, **worse than the 5 % cut (0.3805) whose state lies inside the 2 % space**: the optimizer ended in a worse basin (pulls \|p\| 4.7 vs 2.0); **Bmad vs measured 1.36**, surrogate claims 1.01, surrogate vs Bmad 1.01 (dishonest again; the 5 % / 10 % cuts were 0.59 / 0.58) |
| GPU 0 | Same 2 % cut, started at the 5 % fit's state | E331_G_scratch_sub02_from05 | done 00:02 (116 min): fit loss **0.3695** (5 % cut 0.3805, cold 2 % 0.4156), but in the cold run's region (pull rms 0.73: S2ELkG +2.7, witness laser length -2.0); **Bmad vs measured 1.29** (5 % cut 1.00), surrogate vs Bmad 0.90: surrogate error, not a better state |
| GPU 0 | Shared-state joint E300 + E331 fit, 20 joint directions | E300+E331_A_G_scratch_subJ05 | done 18:36 (135 min): loss 0.4627, **E300 0.8414** (earlier joint fits 0.58-0.65), E331 0.3909 (E331 alone at 5 %: 0.3805); the shared sextupole / launch-quad moves are 0.1-0.5 sigma in E331's wide priors but 1.4-5 sigma in E300's 1 % readback priors; E331 half's Bmad check done 03:08: **Bmad vs measured 1.15** (E331-only 5 % cut 1.00, prior 1.56), surrogate claims 0.98, surrogate vs Bmad 0.90 (5 % cut 0.59) |
| GPU 0 | Joint E300 + E331 sensitivity (shared-state coordinates) | results/stageG/identifiability/joint_scratch_prior | done 12:10: 20 directions at 5 % (E331 alone 16); E300 adds little |
| CPU (60 workers) | Known-answer state B (inputs drawn at 1 sigma, seed 20261108, pull rms 0.88): Impact-T + Bmad at 237 steps, then its targets | s2e_probe_E331_tB, results/stageG/truth/tB | done 00:34: 237 ok, 0 failed; 237 targets |
| CPU (60 workers) | Bmad checks, polled in priority order: the three real-data restricted fits, then Bmad at each recovery fit's recovered state (scored against the known-answer images) | s2e_probe_E331_{sub05,noinj,noinjsext}, s2e_probe_E331_R_* | done: recovery A full (03:34), real-data identified directions (05:21), recovery A identified directions (07:11); recovery B full running since 07:12 |
| GPU 0 + CPU | New order (Ryan 11-09 ~08:40), file-driven queues since 08:48 (scripts/stageG_jobqueue_{gpu,cpu}.sh, lists in results/stageG/queue/), each fit Bmad-checked on the CPU | real-data injector + sextupoles frozen (running since 10:39, ~12:30) -> identified-direction cuts 10 % (~14:25), 2 % (~16:15) -> shared-state joint fit restricted to the 20 joint directions (~18:45) -> retraining (~22:15) -> the new model's tests: error at both truths, recovery B / A full, real-data full and identified-directions fits (~05:45 Tue) -> recovery hand subsets (4), knob prior 1e-2 / 1e-3 on recovery B, two-surrogate fits (3) (~Tue evening) | estimates |
| GPU 0 | Retraining (Ryan 11-09): fine-tune the from-scratch MFFF model, ~30 epochs, same recipe, on the pool + BC20 block + every Bmad probe row with MFFF beams except the two known-answer states (unweighted); then the new model's error at both truths, recovery A / B full fits, real-data full and identified-directions fits, Bmad-checked | | done 22:02 (c_g_probe_ema; val loss 3.21 -> 2.87, spacing MAE 6.5 -> 5.2 um, no overfitting). Error at the truths A / B 0.566 / 0.331 (old 0.582 / 0.312). **Recovery B full done 03:38: pull error rms 1.28 (old model 1.14, truth 0.88)**, identified directions 0.74 (0.84), outside 1.52 (1.29), sextupoles 1.70 (1.12), per-run L2 0.72 deg (0.41); fit loss 0.183 vs 0.331 at the truth, so retraining did not fix recovery. **Recovery A full done 05:22: 1.31 (old model 1.50, truth 1.01)**, sextupoles 2.20 (2.53). Neither recovery gets closer than the prior. Real-data full fit 0.3194 (old model 0.3223), 5 % cut fit 0.3819 (0.3805), done 09:14; **full fit's Bmad check 13:12: Bmad vs measured 1.44 (surrogate claims 0.80; old model's full fit 1.50)**; the 5 % cut's check is in the CPU list |
| GPU 0 | Recovery hand subsets (old from-scratch model): A with the injector frozen, A injector + sextupoles frozen, B the same two | E331_R_gb_noinj, _noinjsext, E331_R_tB_noinj, _noinjsext | A injector frozen done 10:57 (102 min): pull error rms 1.30 (full fit 1.50, identified directions 1.06, truth 1.01); sextupoles still 2.43 (2.53), linac 1.56 (1.84); per-run L1 error grows to 1.44 deg (full 0.83), all one sign: L1 takes up the frozen injector. A injector + sextupoles frozen done 12:40: pull error 1.10, inside the identified directions 0.94 (truth 1.08), but on the 22 inputs left free 0.99 vs 0.80 at the prior (L0B phase, L2 energy offset, YC1FF wrong); B injector frozen done 14:29: pull error 1.17 (full fit 1.14, prior 0.88), no help: sextupoles and linac inputs take the error; B injector + sextupoles frozen running since 14:29 (~16:15); Bmad checks in the CPU list |

Scripts: scripts/stageG_ident_gpu_queue.sh, stageG_ident_cpu_queue.sh, stageG_ident_{gpu,cpu}_queue2.sh (logs results/stageG/logs/). Ryan pulled FACET2-S2E's main checkout to 88841b6 on 11-08 21:57; that version imports facet2_daq, which bmad-qpad-dev lacks, so the probes run on a detached worktree at 361671f (twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f), the version every earlier probe used (Ryan 11-08: fine to stay on it for now).

## Energy-reference test (Ryan 11-09, high priority; plan docs/stageG_energy_reference_plan.md)

Our Bmad tracking holds the lattice energy, so the wakes leave the beam 1-2 % below the bend energies (4-7 mm off axis at the BC20 sextupoles); the machine's feedbacks hold the beam. New tracking option (twobunch-s2e-rl stageG-energyfb c3a434a): beam held at the design energies by a cavity feedback through the cavities' GRADIENT_ERR (P0C and magnets stay at design), energy-offset knobs removed, ISR fluctuations off (Bmad's ISR maps need the wakeless single-particle orbit, which the feedback sends 1.4 % high at BC20). The first version (a3d97b9: GRADIENT raised, magnet fields held) let P0C rise 1.4 % above the beam and lost the reference particle at the Q1EL aperture in 47 of P1's first 60 rows.

| Where | Job | Tag | State |
|---|---|---|---|
| CPU (4 cores) | Validation: 2 prior-state rows (16022 step 15, 16029 step 14), with and without the feedback | s2e_efbval_cavity / s2e_efbval_none | done 19:05: feedback exact (energies within 0.02 %, fields held, twin bit-identical); with CSR the beam-held frame over-compresses this state and BC20 loses 70-80 % (CSR off: centroids collapse from +5 mm to 0, no loss) |
| CPU (3 cores) | Validation of the GRADIENT_ERR fix: rows 249, 296 (failed before), 265 (ok before) | s2e_efbval2_cavity | done 20:50: 265 matches the field-held row within ~1 %, P0C at design; 249 and 296 still lose the reference particle at Q1EL (the wakeless single-particle orbit, needed for the ISR maps, ends 1.4 % high) |
| CPU (3 + 3 cores) | Validation with ISR fluctuations off (rows 249, 265, 296), and the same rows without the feedback with ISR off vs the existing probe (ISR's effect) | s2e_efbval3_cavity, s2e_isrcheck_none | done 21:25: 249 and 265 track (energies within 0.02 %), 296 loses the whole beam (now recorded as transmission 0); ISR off leaves sigma_z and transmission at MFFF / XTCAVF unchanged, witness emittance 1-2 %. At fixed knobs BC20 transmits 30-36 % (CSR blow-up in BC20's first bends; the BC20 knobs were set for the beam 1.5 % low) |
| CPU (60 workers) | P1: E331 prior state with the feedback, paired with the existing probe (237 rows) | s2e_efb_E331_prior | done 23:16 (237 ok; energies within 0.03 %): **XTCAVF transmission 21 %, a Bmad CSR artefact (see the BC20 diagnostics row)** (twin 100 %), loss in BC20's first bends, 20 rows lose everything; at equal BC14 bunch length the twin keeps 100 %, so it is a BC20 effect; image distance 1.82 (twin 1.56); BC11 6 % and BC14 more compressed: L2 re-anchor ~-0.95 deg (0.71-1.27 by run); log 23:16, results/stageG/identifiability/energyfb_analysis_s2e_efb_E331_prior.txt |
| CPU (1-4 cores) | BC20 diagnostics: profile through BC20, re-tracks from BEGBC20, cross-tracks, fresh-Tao lattice steps, orbit scan | data/efbdbg_bc20* | **the BC20 loss is a Bmad artefact** (00:50): the GRADIENT_ERR settings alone make Bmad's CSR blow any beam up in B1LE (even a lone witness, 57 -> 1016 MeV), removing them restores it; the only BC20 difference is Tao's wakeless single-particle orbit (+1.85 % at BEGBC20), which Bmad uses to build the 1-D CSR reference trajectory; orbit scan running (~01:15) |
| CPU (60 workers) | P2: E331 identified-directions (5 % cut) state with the feedback (237 rows) | s2e_efb_E331_sub05 | done 00:47 (237 ok), scored 01:11; same artefact as P1 (invalid from BC20 on) |
| CPU (3 cores) | Fix validation: split final pass at BEGBC20 with GRADIENT_ERR restored (stageG-energyfb cbcf8ab), P1 rows 249 / 265 / 296 | s2e_efbval4_cavity | done 01:24: upstream identical to P1, BC20 onward 99.97-99.99 % to XTCAVF; XTCAVF sigma_z 43 / 29 / 82 um vs 156 / 109 / 47 um in the old frame (stronger BC11 / BC14 compression carries through) |
| CPU (60 workers) | P1 and P2 again with the fix (prior state; 5 % cut state), paired with the old probes | s2e_efb2_E331_prior, s2e_efb2_E331_sub05 | P1 done 05:19: **transmission 100 %**; Bmad vs measured 1.82 (twin 1.56), separation 0.42 (twin 1.41): the drive-witness spacing at XTCAVF collapses (219 -> -6 um median), half in BC11 / BC14, half in BC20, whose pair R56 is 6.6 mm on energy vs 0.76 mm in the twin (T566 -168 mm; the twin's beam 1.5 % low cancelled most of R56). P2 done 07:30: transmission 100 %, **Bmad vs measured 1.56 (old frame 1.00)**, same BC20 mechanism (pair R56 6.2 vs 0.57 mm); the CPU queue list was restored 07:30 |
| | **Review 11-10 09:00 (log): the feedback targets Bmad's P0C, 3.5 MeV below the machine at DL10 / BC11 (121.47 / 331.47 vs 125.1 / 335.0 MeV; Bmad L0AFEND 64.0 vs the injector beam 68.2 MeV)**; ~100 um of the upstream spacing loss is the old frame's DL10 artefact (beam 3 % above P0C, T566 -230 mm), not BC11 / BC14 compression | | P1b and any re-tracking wait for the reference-energy fix (Ryan) |
| CPU (3 cores, then 60 workers) | **Reference fix (Ryan 11-10): design reference, P0C 125 / 335 / 4500 / 10000 MeV** (stageG-energyfb 657d359; L0B's lattice voltage solved per row, energy-offset inputs ignored); validation rows 249 / 265 / 296, then P1 again on the design reference | s2e_efbval5_cavity, s2e_efb3_E331_prior | validation passed 13:08 (targets 125.00 / 335.00 / 4499.92 / 9999.92 MeV, 100 % transmission, spacing within a few um of the pre-fix rows); P1 on the design reference running (chain3, ~15:35 scored; CPU queue list paused, restored automatically); reviewer agent auditing the modelling assumptions (results/stageG/review_1110b/) before any large data generation |
| CPU (3 cores, then 60 workers) | **L1XF X-band wake removed (Ryan 11-10)**: FACET2-S2E local branch no-l1xf-wake 8837d9f (worktree twobunch-s2e-rl/.worktrees/FACET2-S2E_361671f_noL1XFwake); validation rows, then the E331 prior state in the final setup (design reference, no wake) | s2e_efbval6_cavity, s2e_efb4_E331_prior | validation passed 14:44 (pair 20-30 um closer at the XTCAV than with the wake); s2e_efb3_E331_prior (design reference, with the wake) scored 15:26: Bmad vs measured 1.82, separation 0.41, median XTCAVF spacing -9 um; final-setup run s2e_efb4_E331_prior running since 15:27 (chain4, ~17:40 scored); CPU queue list paused until then (cpu_items.before_efb4.txt). Also decided: mover box +-2 mm about zero (goes into the new sweep set), laser heater stays off |
| | **Review 11-10 13:45 (log) before any large data generation, waits for Ryan:** (1) the golden centre is not a two-bunch working point in the new frame (XTCAVF spacing 200 -> 8 um): pilot of a few hundred rows to pick the box centre; (2) the lattice applies an X-band wake from L1XF, which the machine does not have (~0.4-0.8 deg of L1); (3) energy offsets as feedback-target offsets (BC14 steps vary 0.1-0.45 % rms, BC20 unchecked); (4) mover box; (5) CSR bins; (6) laser heater | | waits for Ryan |
| | Ryan's calls: keep the split-pass fix or switch to assert mode (FACET2-S2E's instant energy reset at BC14 / BC20); P1b (prior state with L1 +1.2 deg, L2 re-measured): re-anchor only, or also re-tune BC20 | | waits for Ryan |
| CPU | The other Bmad checks (joint fit, warm 2 % rerun, new-model checks, recovery subsets) | cpu_items.txt | jointA done 03:08; paused for the second pass (#EFB2), restored automatically after P2 |

**L1 per BC11-BLEN episode** (Ryan 11-09: the L1 model going forward): run_stageE_fit.py --l1-episodes E331, one L1 per episode = logbook setting + residual (0.3 deg) + drift at the lock (free since 11-10, Ryan; was +0.2 +- 0.15 deg/h) + session offset (table results/stageG/identifiability/e331_l1_episodes.txt). First fit: E331_G_scratch_sub05_l1ep (the 5 % cut fit with only this changed) done 01:51: fit loss 0.3827 (free per-run L1: 0.3805), but the fitted drift is -0.58 deg/h, against the +0.2 +- 0.15 prior (the lambda-scaled priors are weak next to the images); Bmad check done 11:21 (old frame): **Bmad vs measured 1.03** (free per-run L1 1.00), surrogate claims 0.95, surrogate vs Bmad 0.60 (0.59), so tying L1 per episode costs ~0.03 in Bmad and the surrogate stays honest.

## Queue

Times are estimates.

| Where | Job | Tag | Start | End |
|---|---|---|---|---|
| GPU 1 | Reserved for Ryan (indefinitely, 11-08) | | | |
| CPU (100 workers) | Conformal calibration set, deployed-model box (1000 independent simulations; twobunch-s2e-rl conformal/, branch conformal) | narrow_uniform_2026-11-06 | Fri 17:28; server crash Fri ~21:20 with 400 of 1001 injector beams done (all 400 checked and kept); resumed Sat 19:39; stopped again by the Sat ~22:18 reboot with 700 done (all checked and kept); resumed Sat 22:42 | done Sun 04:37: 1000 of 1000 rows succeeded, 0 failed; checksums written and verified, data read-only (not committed yet) |
| CPU (6 workers) | Reproduction check for that set (4 training rows re-run, must match exactly) | repro_check_2026-11-06 | Fri 17:28 | done 18:44, passed: all 4 rows bit-for-bit identical |
| GPU 0 | Old-frame from-scratch model, joint fit, streak free (re-run after the crash, alongside the training) | E300+E331_B_F3b_f | Sat 22:43 | done Sun 04:26 (339 min, 2.3x its time alone): image loss 0.3178, see Results |
| GPU 0 | From-scratch MFFF model training, resumed from epoch 91 | xtcav24g_mfff_scratch200 | Sat 22:40 | done Sun 11:51; exported c_g_scratch_ema 11:51 |
| GPU 0 | Then: export, Bmad-probe scores, from-scratch MFFF model's E331 fit, streak bounded | E331_G_scratch_vb10 | probes 11:51-11:54 (see below), fit 11:54 | done 13:29 (95 min): image loss 0.3223, see Results |
| GPU 0 | Then: from-scratch MFFF model, joint E300 + E331 fit, streak bounded | E300+E331_B_G_scratch_vb10 | Sun 13:29 | done 15:59 (148 min): image loss 0.3713, see Results; both GPUs now idle |
| CPU (100 workers) | Bmad probe of the from-scratch MFFF model's E331 fit (fitted and reset states, 474 rows), then scored against the surrogate and the measured images (Ryan 11-08) | s2e_probe_E331_gs | Sun 13:33 | done 16:52: the fit's gain is almost all surrogate error, see below |

Scripts after the crash: scripts/stageG_resume_parallel.sh (Ryan's 11-07 order: the old-frame fit alongside the training), running since 11-07 22:40 (pid 43238; a 22:39 start stopped at once because train.py refused to overwrite run.json, fixed in facet2-twobunch-cnf a24963e; the old run.json is kept as run_before_resume.json); log results/stageF/logs/stageG_resume_after_crash.log. The conformal session's scripts/stageG_resume_after_crash.sh (old-frame fit last) was killed 11-07 ~20:00 (Ryan); not used. Logs in results/stageF/logs/.

Notebook write-up (draft, for Ryan to promote): lab-notebook/claude/drafts/2026-11-08_gpsr-stageEFG-e331-mfff.md (Stages E, F and G), figures lab-notebook/images/2026-11-08_stageEFG_*.png.

## Results so far

| Fit | Model | Image loss (E300 / E331) | Streak |
|---|---|---|---|
| Joint E300 + E331, streak free | **Old-frame from-scratch model** (11-08 04:26) | **0.3178** (**0.578** / 0.268) | -48 % |
| Joint E300 + E331, streak bounded | BC20 fine-tuned MFFF model | 0.3372 (0.632 / 0.281) | -7 % |
| Joint E300 + E331, streak bounded | From-scratch MFFF model (11-08 15:59) | 0.3713 (0.649 / 0.319) | -9 % |
| Joint E300 + E331, streak bounded | Old-frame from-scratch model | 0.3423 (**0.587** / 0.296) | -9 % |
| Joint E300 + E331, streak bounded | Widebox model | 0.3508 (0.606 / 0.302) | -8 % |
| Joint E300 + E331, streak bounded | Warm-started control | 0.3520 (0.601 / 0.305) | -8 % |
| Joint E300 + E331, streak free | Warm-started control | 0.3404 (0.608 / 0.290) | -38 % |
| E331 only, streak bounded | BC20 fine-tuned MFFF model | 0.2882 | -7 % |
| E331 only, streak bounded | From-scratch MFFF model (11-08 13:29) | 0.3223 | -9 % |
| E331 only, streak bounded | Early MFFF model, five new inputs held | 0.2879 | -7 % |
| E331 only, streak bounded | Old-frame from-scratch model | 0.3031 | -9 % |
| E331 only, streak bounded | Widebox model / warm-started control | 0.3067 / 0.3087 | -8 % |
| E331 only, streak free | **Old-frame from-scratch model** | **0.2719** | -47 % |
| E331 only, streak free | Warm-started control | 0.2911 | -40 % |

- Bmad probes, surrogate / Bmad bunch length (1.00 = right), 11-08: the from-scratch MFFF model gets the witness right where every earlier MFFF model ran short. Witness rms 0.96 / 0.99 / 1.00 on the three probe sets (fitted states of the warm-started control's E331 fit, of the same frozen, and of the BC20 model's E331 fit), core 90 % 1.02-1.05; the BC20 model scores 0.81 / 0.93 / 0.61 there, the old-frame from-scratch model 0.91 / 0.95 (it cannot score the MFFF set). Drive within 3 %, except +13 % at the BC20 fit's sextupole-pulled state (1.01 at its reset). Spacing 1.00-1.01.
- Bmad check of the from-scratch MFFF model's E331 fit (11-08 16:52, data/s2e_probe_E331_gs): the surrogate says its fit cuts the image distance by 48 % (1.55 -> 0.80), Bmad says 4 % (1.56 -> 1.50; 9 of 12 runs a little better, 3 worse). At the reset state this model and Bmad agree closely (image distance between them 0.64, separation ratio 0.99, spacing 1.00), and both sit ~1.55 from the measured images. The fit's injector pulls make Bmad's witness much longer (69.7 vs 39.5 µm rms; witness band 3.2x measured in Bmad, 1.8x in the surrogate), which the surrogate underestimates (0.87x), so the fit gains where the model is wrong again. In Bmad, the BC20 fit's state (1.27) is still better than this one (1.50).
- More training? (11-08 ~21:00, analysis only): the from-scratch MFFF model is not overfitting and its curves flatten because the cosine learning rate anneals out, so a longer schedule would likely help the validation numbers a little. But both MFFF fits go about twice as far from the training rows as their reset states (beyond 90 % of validation rows), and the model's bunch-length error vs Bmad grows there (witness 4.7 % -> 13.9 % at its own fit). More data where the fits go, or a fit penalty for leaving the data, would help more. Details in stageG_log.md.
- Bmad check of the BC20 model's E331 fit (done 14:20): the sextupole pull is mostly not real. Image distance to the measured images, lower is better:

| Machine state | Bmad, fit's streak | Bmad, nominal streak | Surrogate |
|---|---|---|---|
| Old frame (golden sextupoles), reset | 1.26 | 1.29 | 1.14 |
| Old frame, fitted (warm-started control, streak -40 %) | 0.88 | 1.24 | 0.71 |
| MFFF (04-15 readback sextupoles), reset | 1.63 | 1.64 | 1.55 |
| MFFF, fitted (BC20 model, streak -7 %) | 1.27 | 1.29 | 0.70 |

  The surrogate claims a 55 % improvement, Bmad sees 22 %. At nominal streak Bmad rates the golden reset and both fitted states the same (1.24-1.29); only the -40 % streak gets Bmad to ~0.9. Bmad matches E331 worse at the machine's readback sextupoles than at the S2E golden ones (not yet isolated from the launch quads and correctors).

## Terms

- E331 fit: fit to the E331 runs only. Joint fit (variant B, every joint fit in the Results table): E300 and E331 fitted together, but with one machine state per day; only the image blur is shared. Shared-state joint fit (variant A): one machine state for both days, except the cathode charge, laser delay and pulse lengths, and the FF settings. (Corrected 11-09: this line used to call variant B one shared state.)
- Streak bounded: the TCAV streak calibration may move at most +-10 %. Streak free: a soft 10 % prior only (it went to -40 % before).
- Reset state: every fitted knob back at its prior centre (for E331: the 04-15 readbacks and the 05-01 06:40 FF printout).
- Witness / drive length ratio: surrogate bunch length divided by Bmad's at the same settings (1.00 = right).
