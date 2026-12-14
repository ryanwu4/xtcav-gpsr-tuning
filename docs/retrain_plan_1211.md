# Surrogate retrain (plan step 5), 12-11

Status: APPROVED 12-12 (Ryan: mover range option a, horizontal offsets ±4 mm, vertical ±2 mm — unless the S1EL_x Bmad scan shows Bmad best near −1.4 mm, then about ±3 mm; quad prior σ 0.5 % about the readbacks). Decisions already made are marked (Ryan).

## Decided (Ryan, 12-11 13:5x–14:44)

- Targeted extension of the training data, then train from scratch on all rows; ALSO fine-tune the current surrogate (c_h_long_nolatent_ema) on the new rows on the other GPU; both judged by the acceptance test below.
- New inputs: BC20 quads Q1E and Q3E with LEFT and RIGHT separate (Q1EL, Q1ER, Q3EL = Q3EL_1 + Q3EL_2, Q3ER = Q3ER_1 + Q3ER_2). Fit prior (Ryan 12-12): centred on the 12-03/04 readbacks (Q1EL +0.57 %, Q1ER +1.46 %, Q3EL +0.66 %, Q3ER +0.94 % above the 2024 defaults Q1E 161.311 / Q3E 110.217 kG; same both days), σ 0.5 %, limit ±1 %. Training range ±3 % about the readbacks (contains every default, so the prior can be widened later without new data). Q2E / Q4E / Q5E stay at the defaults; Q6E stays the existing input.
- CSR: Bmad's 1-D model, as in every existing row.
- No incoming-Twiss inputs.
- Acceptance: not worse than the current surrogate on existing held-out rows and on the Bmad-probed fitted states (ranking measures beside percent error); clearly better on new held-out rows in the extended region; a fit made with it ranked the same way by the surrogate and by Bmad.

## Evidence for the mover range and the sampling (log 12-11)

- S1EL_x is on a bound in every fit: −1.40 mm (the original prior's −2σ clip) or −2.00 mm (the training box) with wider priors. The other offsets stay within about ±1.4 mm.
- Wider-mover fits fail Bmad on 12-03 (+0.05..+0.07) while the surrogate sees a gain; the surrogate's error grows on nearly every row.
- S1EL_x reset check (only S1EL_x moved back to −1.40 mm): the surrogate's extra error falls by only a quarter to a third (12-03: +0.244 → +0.245 median, paired −0.026 against a +0.08 gap; 12-04 −0.011 against +0.047). Most of the extra error comes from the other inputs that moved with the wider priors (BC20 energy, laser timing, drive pulse length, the other x offsets).
- So the new rows must (a) let S1EL_x go past −2 mm and (b) cover the fits' working region densely.

## Proposed generation (for Ryan's OK)

- About 3,500 new Bmad rows, reusing existing injector beams (no new Impact-T runs). 10 % held out by injector point; 22 % paired rows with the golden injector (the trainer's paired loss), as stage 2.
- Per row, as the stage-1 draw (L1 / L2 half near the measured scans, half whole box; sextupoles 80 % near the readbacks; BC14 / BC20 energy, launch quads, Q6E as before), plus:
  - the four new quad strengths, each uniform within ±3 % of its default, left and right independent;
  - the four horizontal offsets: half drawn about the fitted working region (normal about the fitted offsets of the controls and packages, σ 1 mm), half uniform over the extended range; vertical offsets as before (70 % ±1 mm, 30 % ±2 mm).
- Injector points: drawn from the existing points weighted toward the fits' working region (half) and the whole injector box (half).
- New held-out set for the acceptance test: 300 rows in the extended region (outer mover range and the working region), never trained on.

## Code changes (twobunch-s2e-rl, a branch; nothing in FACET2-S2E)

- Bmad runner: after setLattice, set Q1EL, Q1ER, Q3EL_1/_2, Q3ER_1/_2 per row from the row's settings (set_lattice.setQuadkG), with a read-back check in the test batch.
- Sweep set: the current 35 inputs + the 4 quads = 39; the horizontal offsets' bounds widened to the chosen range.
- Preprocessing: older campaigns declare the 2024 default strengths for the 4 quads explicitly (preprocessing refuses silent defaults by design).
- Fine-tune: the input layer widened by 4 with zero weights, so the fine-tune starts exactly at today's model.

## Gates and cost

- Test batch of 32 rows first: the quad settings reach Bmad (read back from Tao; Q3E +1 % gives R56 ≈ −5.74 mm), row timing, preprocessing of a mixed old + new table.
- Bmad: about 1 day for 3,500 rows on the server (other Bmad checks wait on the shared lock; at least 16 cores kept free for the LCLS session).
- Training: about 30 h from scratch on one GPU; the fine-tune in parallel on the other. Then the acceptance test (about half a day of Bmad probes).
