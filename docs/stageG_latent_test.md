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

### Result

Filled in when the run is scored.

### Figures (11-24)

`scripts/stageG_latent_test_figure.py` draws the 6D error of a model with the latent beside one without it, on the same 480 held-out beams; output in `results/stageG/latent_test/figures/`.

- `latent_vs_none_74k_radius.png`: per-beam 6D radius, and the share of simulated particles outside each radius against a perfect flow. With the latent 32 % / 37 % of the particles (drive / witness) lie outside the radius that should hold 95 %; without it 12 % / 15 %; a perfect flow has 5 %.
- `latent_vs_none_74k_paired.png`: the same beams in both models. 480 of 480 drive beams and 479 of 480 witness beams are better without the latent.
- To be redrawn for the incumbent against the 148k-step no-latent model when that run is scored.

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
