# Beam-latent test (started 2026-11-23 00:04)

Own page for this test, at Ryan's choice (11-22): the Stage G status page and log belong to the session running the E300 fits and are not edited from here.

## Why

- Jessie's conformal report card looked worse for the energy-feedback surrogate (`with2abc_tw512_long`, bundle `c_h_long_ema`) than for the shipped `c_b3_ema`. The analysis of 11-22 split that in two.
- **Error bars on beam properties:** explained by the calibration draw. The calibration set is uniform over the 35-input box; 99 % of its rows have sextupole strengths and movers both wide, against 5 % of the training rows. On held-out training rows the new model's bars equal `c_b3_ema`'s.
- **6D region:** a property of the model. The card pulls each simulated beam back through the flow and takes the radius that holds 95 % of its particles (3.55 for a perfect flow). Median held-out row, drive / witness:

| Model | Latent from the knobs (the card's score) | Latent inferred from the beam |
|---|---|---|
| `c_b3_ema` | 3.79 / 3.88 | 3.77 / 3.87 |
| Incumbent | 5.30 / 5.84 | 3.64 / 3.63 |
| Old-frame from-scratch model | 7.78 / 8.75 | 3.57 / 3.56 |

- The flow has a per-beam latent: eight numbers drawn once per bunch, predicted from the knobs when sampling and inferred from the simulated beam in training. The incumbent's flow is near perfect given the inferred latent; what is missing is the step from the knobs to the latent. The simulation is deterministic, so that is information the model did not learn from the knobs.
- Ryan's question (11-22): would the same training without the latent improve this?

## What runs

`scripts/stageG_latent_test_chain.sh`, systemd scope `stageG-latent-test-1123`, GPU 1 only, log `results/stageG/logs/latent_test_chain.log`.

| Step | Run | What differs from its baseline | Length |
|---|---|---|---|
| 1 | `with2abc_tw512_long_kl1` | fine-tune of the incumbent, lr 1e-4, KL weight 1 (control for the extra epochs) | 30 epochs, 5.5k steps |
| 1 | `with2abc_tw512_long_kl10`, `_kl100`, `_kl1000` | the same with the KL weight on the latent at 10, 100, 1000 | 30 epochs each |
| 2 | `with2abc_tw512_nolatent` | the recipe of `with2abc_tw512` from scratch with `--beam-latent-dim 0` | 402 epochs, 74k steps |
| 3 | scoring after each run | `stageG_latent_test_score.py`, `stageG_stage1_surrogate_score.py`, `stageG_latent_test_images.py` | minutes |

- The table of all runs is rewritten after each one: `results/stageG/latent_test/summary.txt` (`scripts/stageG_latent_test_summary.py`).
- Expected: step 1 done about 05:30, step 2 about 19:00 on 11-23.

## Decisions

| Choice | By |
|---|---|
| GPU 1 for this test; all three steps without stopping | Ryan |
| Step 2 runs whatever step 1 shows | Ryan |
| KL weights 10 / 100 / 1000 | Ryan |
| Scoring on held-out rows and the 237 E331 steps only; the conformal calibration set is not used | Ryan |
| Own scripts and this page; commits limited to these files | Ryan |
| Control fine-tune at KL weight 1; fine-tune lr 1e-4, 30 epochs, validation every 5; from-scratch length 74k steps against the 74k sibling; 480 held-out rows for the new score | the assistant |

## What is not touched

- The E300 fit chain (`scripts/stageG_e300_fits.sh`, GPU 0) reads the bundle `models/c_h_long_ema`, the code in `src/` and `facet2-twobunch-cnf`, and the tables in `twobunch-s2e-rl/processed/`. None of these is written or edited.
- New files only: five run folders under `twobunch-s2e-rl/trained/`, five role-map copies under `processed/`, training logs, result files under `results/stageG/latent_test/` and `results/stageG/stage1/surrogate/` (new names), and the four `scripts/stageG_latent_test_*` files.
- The incumbent's checkpoint is the fine-tunes' starting point and is only read.

## How to read the result

- **6D radius from the knobs** should fall toward 3.6–3.9 if less reliance on the latent helps.
- **Slice energy spread ratio** (simulation over surrogate; the incumbent is near 0.8) and the **image error against Bmad** (0.41) show what it costs in sharpness.
- The control at KL weight 1 separates the KL weight's effect from 30 more epochs at a low learning rate.
- The no-latent run compares with `with2abc_tw512` (same recipe and length, with the latent), not with the incumbent, which trained twice as long.

## Results

Filled in as the runs finish. The full table is `results/stageG/latent_test/summary.txt`.

- **11-23 01:13, control (30 more epochs at KL weight 1):** no change from the incumbent. 6D radius from the knobs 5.26 / 5.70 (incumbent 5.28 / 5.75), slice spread 0.81 / 0.76, image error against Bmad 0.407 (0.412), spacing 4.5 µm (4.6). Any change in the KL-weight runs is therefore the KL weight's, not the extra epochs'.
- **11-23 04:29, step 1 done.** A KL weight of 100 removes the reliance on the latent in 30 epochs: the 6D radius from the knobs falls from 5.28 / 5.75 to 3.85 / 3.90, the level of `c_b3_ema` (3.79 / 3.88). A weight of 10 is too weak (5.05 / 5.46); 1000 gives the same as 100.

| Run (480 held-out rows; drive / witness) | 6D radius from the knobs, median | 90th percentile | With the inferred latent | Latent miss, prior widths |
|---|---|---|---|---|
| Incumbent | 5.28 / 5.75 | 6.69 / 7.10 | 3.64 / 3.62 | 1.68 / 1.81 |
| KL weight 1 (control) | 5.26 / 5.70 | 6.69 / 6.99 | 3.64 / 3.62 | 1.71 / 1.80 |
| KL weight 10 | 5.05 / 5.46 | 6.30 / 6.65 | 3.65 / 3.63 | 1.00 / 1.04 |
| KL weight 100 | 3.85 / 3.90 | 4.25 / 4.55 | 3.83 / 3.88 | 0.12 / 0.14 |
| KL weight 1000 | 3.84 / 3.90 | 4.26 / 4.52 | 3.84 / 3.90 | 0.03 / 0.04 |

- At weight 100 and above the latent carries nothing (the inferred latent sits on the prediction from the knobs, and using it changes the radius by 0.02). The shape it used to carry moved into the part of the flow that reads the knobs, with a small loss: the radius with the inferred latent rises from 3.64 to 3.83.
- **What it costs (KL weight 100 against the incumbent):**

| Score | Incumbent | KL weight 100 |
|---|---|---|
| Slice energy spread ratio, drive / witness | 0.81 / 0.76 | 0.83 / 0.76 |
| LPS image, wrong-charge share, drive / witness | 0.32 / 0.37 | 0.27 / 0.34 |
| Image error against Bmad, 237 E331 steps | 0.412 | 0.421 |
| Spacing error, µm | 4.6 | 4.5 |
| x offset error, µm | 208 | 202 |
| x size error, %, drive / witness | 12 / 14 | 12 / 13 |
| Bunch length error, %, drive / witness | 7 / 6 | 6 / 6 |
| Core emittance x error, %, drive / witness | 36 / 32 | 39 / 36 |
| Core emittance y error, %, drive / witness | 35 / 35 | 32 / 39 |

- The costs are in the core emittances (x for both bunches, y for the witness; the surrogate's emittance runs higher, median ratio 1.08 → 1.14 for drive x) and one hundredth in the image error against Bmad. Sizes, spacing, bunch length and slice energy spread do not move; the LPS image improves.
- **Reading:** the latent was a shortcut, not information the knobs lack. The flow can describe the beam from the knobs alone almost as well as with the inferred latent once the training stops rewarding the latent. Not yet checked on the conformal calibration set (kept out of this test by Ryan's choice).
- **11-23 18:15, step 2 done; chain finished.** The model trained from scratch without the latent reaches the same 6D radius as the KL-weight-100 fine-tune, and is otherwise about level with its like-for-like sibling.

| Score (drive / witness) | Sibling: latent, 74k steps | No latent, 74k steps | For reference: KL weight 100 fine-tune |
|---|---|---|---|
| 6D radius from the knobs, median | 4.96 / 5.07 | 3.86 / 3.90 | 3.85 / 3.90 |
| 6D radius from the knobs, 90th percentile | 5.94 / 6.45 | 4.35 / 4.48 | 4.25 / 4.55 |
| Slice energy spread ratio | 0.79 / 0.71 | 0.79 / 0.69 | 0.83 / 0.76 |
| LPS image, wrong-charge share | 0.36 / 0.42 | 0.30 / 0.39 | 0.27 / 0.34 |
| Image error against Bmad, 237 E331 steps | 0.451 | 0.454 | 0.421 |
| Spacing error, µm | 4.8 | 5.1 | 4.5 |
| x offset error, µm | 251 | 240 | 202 |
| x size error, % | 15 / 16 | 15 / 14 | 12 / 13 |
| y size error, % | 19 / 16 | 17 / 18 | 15 / 15 |
| Bunch length error, % | 8 / 8 | 6 / 7 | 6 / 6 |
| Core emittance x error, % | 40 / 35 | 40 / 41 | 39 / 36 |
| Core emittance y error, % | 41 / 39 | 42 / 42 | 32 / 38 |

- Against the sibling, dropping the latent costs the witness core emittance (x 35 → 41 %, with the surrogate's core emittance running higher: median ratio 1.05 → 1.16) and 0.3 µm of spacing; it gains in bunch length and the LPS image; the image error against Bmad is the same.
- Both routes land on the same 6D radius (3.85–3.90), which is also `c_b3_ema`'s (3.79 / 3.88). None reaches the 3.6 the incumbent shows with the inferred latent.

## Conclusion

- **Ryan's question:** yes. The same training without the latent gives a 6D region score at `c_b3_ema`'s level, at little cost elsewhere.
- **The latent is a shortcut, not missing information.** The same result comes from keeping the latent and raising its KL weight to 100, in a one-hour fine-tune.
- **Best model of this test:** the KL-weight-100 fine-tune of the incumbent (`with2abc_tw512_long_kl100`). It keeps the incumbent's 148k steps of training, so it beats the 74k-step no-latent model on every beam number.
- **Not done, Ryan's to decide:** bundling that model under a new name, running Jessie's conformal card on it, and whether any fit should switch to it. The incumbent bundle is unchanged.
- **Untested:** a from-scratch run with the KL weight at 100 from the start, and a 148k-step run without the latent.

## Follow-up: no latent at the incumbent's length (started 2026-11-24 19:16)

- **Why:** in the KL-weight-100 fine-tune the latent is inert: drawing it from the prior instead of using its mean leaves the 6D radius at 3.88 / 3.88 → 3.88 / 3.90 (160 held-out rows). A model without the latent is the cleaner design, but the 74k-step run cannot say how it does at full length.
- **Run:** `with2abc_tw512_long_nolatent`, 804 epochs (148k steps) from scratch; the only setting that differs from the incumbent is `--beam-latent-dim 0` (checked against the incumbent's recorded settings). `scripts/stageG_latent_test_long.sh`, scope `stageG-latent-long-1124`, GPU 1, log `results/stageG/logs/latent_test_long.log`. Expected done about 22:40 on 11-25; scored with the same three scripts into the same table.
- **Decisions (Ryan, 11-24):** start it on GPU 1; "if this performs well, this should be our new incumbent model".
- **Compare with:** the incumbent and its KL-weight-100 fine-tune.
- Nothing that exists is changed; the incumbent bundle stays as it is until Ryan has seen the result.

### Result (11-25 22:38)

Training finished 22:33 on 11-25 (27 h 17 min), scored by 22:38. Drive / witness; 480 held-out rows, 287 for the beam numbers at XTCAVF, 237 E331 steps for the image error.

| | Incumbent (latent) | No latent, 148k steps | Bar |
|---|---|---|---|
| 6D radius from the knobs (3.55 = perfect) | 5.28 / 5.75 | **3.82 / 3.90** | ≤ 4.0, met |
| Image error against Bmad | 0.412 | 0.420 | ≤ 0.43, met |
| Spacing error | 4.6 µm | 4.9 µm | ≤ 5.0 µm, met (4.92) |
| Slice energy spread, simulation over surrogate | 0.81 / 0.76 | 0.83 / 0.74 | |
| LPS image error | 0.32 / 0.37 | 0.27 / 0.35 | |
| x offset | 208 µm | 224 µm | |
| x size | 12 / 14 % | 12 / 14 % | |
| Bunch length | 7 / 6 % | 5 / 6 % | |
| Core emittance x | 36 / 32 % | 37 / 34 % | |
| Core emittance y | 35 / 35 % | 33 / 33 % | |

- **The three numeric scores pass.** The 6D radius is at the level of the KL-weight-100 fine-tune and of `c_b3_ema`; every one of the 480 held-out beams, both bunches, is described better than by the incumbent.
- **The cost is small:** spacing error up 0.4 µm (the margin to the bar is 0.08 µm), x offset up 16 µm, image error against Bmad up 0.008. Bunch length, LPS image and core emittance y are slightly better.
- **Longer training helped the no-latent model** as it did the latent one: against the 74k-step no-latent run, image error 0.454 → 0.420, spacing 5.1 → 4.9 µm, x size 15 / 14 → 12 / 14 %.
- **One weaker spot, on the E331 steps only:** the drive bunch's vertical numbers. Drive vertical emittance error 41 % (incumbent 17 %), drive core vertical emittance 53 % (27 %), and the drive vertical size has no rank agreement with Bmad (rank correlation 0.05, incumbent 0.76). Bmad's spread of these numbers over the E331 steps is small, so both models have negative skill there. On the same steps the vertical offsets are better (y offset 9 µm against 16) and the horizontal ones worse (x offset 164 µm against 139). On the held-out rows the two models are level on all of these. Passed on to the fit session.
- **Fourth item of the bar, the short fit with the real runner: passed** (fit session, 22:43). Three iterations of `scripts/run_stageE_fit.py` with `--model cnf_h_long_nolatent_boxcentre` on E300 in tonight's set-up: image loss 1.080 (the incumbent gave 1.042 at the same point), no fitted input outside the training box. Log `results/stageG/logs/fit_smoke_E300_H_long_nolatent_norowcorr.log`. **The bar is met in full; by Ryan's rule of 11-24 this model is the new incumbent.**
- Numbers: `results/stageG/latent_test/summary.txt`, `results/stageG/latent_test/with2abc_tw512_long_nolatent.json`, `results/stageG/stage1/surrogate/with2abc_tw512_long_nolatent{,_images}.json`.

### Figures (11-24)

`scripts/stageG_latent_test_figure.py` draws the 6D error of a model with the latent beside one without it, on the same 480 held-out beams; output in `results/stageG/latent_test/figures/`.

- `latent_vs_none_74k_radius.png`: per-beam 6D radius, and the share of simulated particles outside each radius against a perfect flow. With the latent 32 % / 37 % of the particles (drive / witness) lie outside the radius that should hold 95 %; without it 12 % / 15 %; a perfect flow has 5 %.
- `latent_vs_none_74k_paired.png`: the same beams in both models. 480 of 480 drive beams and 479 of 480 witness beams are better without the latent.
- `latent_vs_none_148k_radius.png`, `latent_vs_none_148k_paired.png` (11-25): the same two figures for the incumbent against the 148k-step no-latent model. Particles outside the radius that should hold 95 %: 32 % / 34 % with the latent, 12 % / 15 % without. 480 of 480 beams of each bunch are better without the latent.

### Handover if the long no-latent run passes (Ryan 11-24 ~20:30)

Ryan: "when you complete this training run and if results are satisfactory, can you send a signal to other agents to use this as the incumbent and rerun the latest fit/training run with this surrogate?" Settled by interview:

| Question | Ryan's answer |
|---|---|
| Pass bar | 6D radius at or below 4.0 for both bunches; image error against Bmad at or below 0.43; spacing error at or below 5.0 µm; a short smoke fit runs with the model |
| What the fit session reruns | the E300-alone full fit and the joint E300 + E331 fit with separate machine states |
| Charge-share correction in the reruns | whatever decisions stand when the training finishes ("it should use the latest decisions") |
| If the bar is missed | report and wait; the incumbent stays |

Steps on a pass:

1. Bundle the model under a new name beside the incumbent's (`models/c_h_long_nolatent_ema`; `facet2-twobunch-cnf/scripts/export_bundle.py`, `configs/knob_meta_stageG_energyfb.yaml`). `models/c_h_long_ema` is not touched.
2. Smoke fit from a scratch copy of the fit runner. The runner asks for the latent at its mean (`scripts/run_stageE_fit.py:433`, `latent_mode="mean"`), and the fit code refuses that for a flow without a latent (`fit.py:589`): a flow without a latent needs `latent_mode=None`. The runner and the model list (`scripts/run_stageD2_reach.py` `CFGS`) belong to the fit session, so that change is theirs to make; the handover message names it.
3. Message the fit session ("GPSR stage D XTCAV fit"): the new bundle, the code change above, the two reruns, the latest decisions, GPU 0.
4. Redraw the figures for the incumbent against the new model; notebook entry in `lab-notebook/claude/analyses/` (Ryan 11-24).
5. (Ryan 11-25) Also message the session working on the RL training run, which builds on whichever surrogate is best ("photoinjector-rl-a5", the only other session on the box as of 11-25): the same result and bundle, and that the model has no latent.

### What was done on the pass (11-25 22:40)

The fit session changed its runner itself before the run finished (its commit `0c55264`: a flow without a latent is accepted, fit model `cnf_h_long_nolatent_boxcentre`), so steps 2 and 3 above changed: no scratch smoke fit; the fit session's chain waits for the bundle and starts with a three-iteration fit with the real runner, which stands for the smoke fit of the bar. The reruns follow Ryan's decisions to that session of 19:36 on 11-25 (no row correction, charge model from the pulses, mover prior 0 ± 1 mm, E300 and E331 each alone from several random starts, a Bmad probe each), which replace the two reruns in the table above.

1. Bundle `models/c_h_long_nolatent_ema` written at 22:42 (checkpoint sha256 `320c808f…`). Exported into a staging folder, checked, then renamed into place: loads with verification, weights identical to the training checkpoint, 35-knob table and `norm.json` identical to `c_h_long_ema`, finite beams at the baseline with a z spacing of 112 µm (incumbent 113 µm). `models/c_h_long_ema` is untouched.
2. Fit session messaged at 22:42: the three scores, the pass, the bundle, the E331 drive-vertical point, GPU 1 free.
3. RL session (`photoinjector-rl-a5`) messaged at 22:43: the result, the bundle and checkpoint paths, that the flow has no latent, and that the model is not yet declared the incumbent.
4. Figures redrawn on GPU 0 (22:43).
5. Fit session's three-iteration check back at 22:44 (passed); its first full fit with the new model started 22:43. RL session told at 22:45 that the bar is met in full.
6. Phase-space figures (`scripts/stageG_latent_test_corner.py`, CPU): `latent_vs_none_148k_corner_{drive,witness}.png` (6D corner plot of one typical held-out beam, Bmad against both models) and `latent_vs_none_148k_lps.png` (z-energy of four held-out beams). The two models draw nearly the same beam in every 2D projection; the 6D gain does not show in any one pair of coordinates.
7. Notebook entry: `lab-notebook/claude/analyses/2026-11-25_surrogate-without-beam-latent.md`.

### Conformal card on the new model (Ryan 11-26)

Ryan: "lets run the conformal card on this model, using the prediction set generated for the previous incumbent eval. include this in the notebook entry". Read as: the calibration set `energyfb_uniform_2026-11-16` (985 settings, uniform over the 35-input box), on which the incumbent's card of 11-22 was made.

- **Run:** Jessie's card code unchanged (`facet2-conformal`, `python -m facet2_conformal.report_card run`), through `scripts/stageG_latent_test_card.py`, which gives a flow without a latent a stand-in for `latent_prior_params` (the card's 6D section asks every flow for it). Same table (`twobunch-s2e-rl/processed/cal_energyfb_uniform_2026-11-16_mfff_P4096_2026-11-17.h5`), same options (`--device cuda --batch 16 --threads 16`, defaults otherwise), GPU 0, 13 min. Log `results/stageG/logs/latent_test_card.log`.
- **Cards:** `results/stageG/latent_test/card/c_h_long_nolatent_ema/` (new) and `card/c_h_long_ema/` (the incumbent's card of 11-22, copied from the session scratchpad so that it is kept). Side by side: `card/compare.txt`; figures `figures/card_bars.png`, `card_region.png` (`scripts/stageG_latent_test_card_figure.py`).

| On the calibration set (drive / witness) | Incumbent (latent) | New (no latent) |
|---|---|---|
| 6D region radius, 90 % of settings (perfect 3.58) | 8.01 / 8.82 | 5.25 / 5.66 |
| Median 6D radius | 6.17 / 6.61 | 4.30 / 4.49 |
| Region volume over a moment ellipsoid's | 3.66 / 32.2 | 0.23 / 0.55 |
| 6D radius per fifth of the phase, drive (L2) | 9.5, 8.5, 7.3, 7.0, 7.1 | 5.8, 5.3, 5.0, 5.0, 5.2 |
| 6D radius per fifth of the phase, witness (L1) | 7.7, 7.8, 8.6, 9.2, 10.2 | 5.4, 5.1, 5.7, 5.6, 6.8 |
| 6D coverage in the worst fifth, one calibration | 72 % / 77 % | 81 % / 79 % |
| Bunch spacing bar | ± 12.9 µm | ± 13.8 µm |
| Emittance x bar | ×/ 1.54 / 1.59 | ×/ 1.55 / 1.55 |
| Emittance y bar | ×/ 1.72 / 1.73 | ×/ 1.75 / 1.68 |
| Slice peak current bar | ×/ 3.66 / 2.99 | ×/ 3.77 / 3.18 |
| LPS image 32 × 32, median share of charge in the wrong pixel | 0.42 / 0.47 | 0.39 / 0.44 |

- **The 6D gain holds on the independent set:** 979 of 985 drive beams and 967 of 970 witness beams are better without the latent; the region is now smaller than the moment ellipsoid. `c_b3_ema` on its own narrower set (Jessie's card): 4.45 / 4.69, 0.19 / 0.49.
- **The beam-property bars are unchanged within a few percent**; spacing and the witness slice peak current slightly wider, the witness emittances slightly tighter.
- **Still uneven over the phase:** worst fifths are the low-L2 end for the drive and the high-L1 end for the witness. The new card's worst case is the drive dispersion x in the top L2 fifth (71 % covered with one calibration; 74 % for the incumbent).
- Added to the notebook entry as its §5.

Open, Ryan's to decide: which settings distribution the conformal bars should hold for (the whole box, as now, or the operating region), and passing the model and card to Jessie.
