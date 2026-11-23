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
