# Two-day state fit with the final-focus orbit (12-06)

Ryan's decisions (12-06 interview, `docs/stageG_log.md` 12-06 11:25): the final-focus correctors are matched the way they are tuned, by steering the model orbit onto the measured one; one offset per BPM and axis is fitted and shared by 12-03 and 12-04; all four correctors (YCORs too) get wide priors about each day's readback; the BC20 energy-setpoint offset prior comes from BPM 2445; random restarts follow once this set-up works.

## Why

- The fitted states put the model orbit at BPMs 3156 / 3218 / 3265 / 3315 1–2.6 mm off the measured orbit (Tao, log 11:05). The images do not see the orbit (beam-frame rendering), so the fit was free to send the beam off-axis through the FF quads, where it makes horizontal dispersion at the XTCAV.
- The overnight XC1FF / XC3FF readback change (−0.0795 / +0.0425 kG·m) would move the model orbit by +0.48 / −0.82 mm at 3156 / 3218; the measured orbit moved −0.10 / +0.13 mm. The correctors were re-steered against another orbit change, so their readbacks cannot be the model's prior centre on their own.
- BPM 2445 reads −0.08 / −0.055 mm on the two days, about −7 / −5 MeV; the fits sat at +20 MeV.

## What gets built

1. **Orbit data** (`scripts/stageG_ff_orbit_data.py`): per fitted step, the medians over the TCAV-off frames (step npz tag `off`, ~19 per step) of x and y at BPMs 3156, 3218, 3265, 3315 (and 2445 for reference), joined to the frames by pulse ID; per-day medians of the FF magnet readbacks. Output `results/stageG/ff_orbit/orbit_<day>.json`.
2. **Second deploy session D1204** in `scripts/run_stageE_fit.py` (backward compatible: every D1203 command and fit JSON behaves as before): the D1203 machinery with its own selection file, L2 reference and FF readbacks (12-04 correctors). Edited in a copy and swapped in atomically, because queued jobs import the script.
3. **Corrector priors about the readback**: `--ff-corrector-sigma SESSION KGM` keeps the readback centre (S20 table) and sets the width of all four correctors; hard bound at `--hard-sigma` as now.
4. **Orbit term** (`scripts/stageG_orbit_fit.py`, a driver like `joint_gpsr_fit.py`): the model centroid (TCAV off) at M5FF / M0EX / M1EX / M2EX for every fitted row, from the same beam the image loss uses (no second surrogate pass); residual = measured − model − c_bpm,axis, with c the 8 shared BPM offsets (parameters of the first session's model, not in the saved state; written to `results/stageE/fits/TAG_orbit.json`). Loss += W · [Σ (r / σ_n)² + Σ (c / σ_c)²]. Defaults: σ_n 50 µm per step median (model error and step-to-step orbit noise), σ_c 0.15 mm (Ryan: 0.1–0.2 mm), W 1e-3.
5. **BC20 energy prior** by the existing options: `--base D1203 BC20EnergyOffset -6.8e6 --base D1204 BC20EnergyOffset -4.6e6 --sigma ... 8e6`.
6. **Random restarts**: offsets uniform in the ±2 mm box, everything else from its prior, one 240-iteration schedule per start, 8 starts of the two-day fit (~95 min each on GPU 0).

## Checks before any production fit

- The fit model's orbit at the four BPMs for a fitted state against Tao's (does the surrogate's centroid at MFFF carry the sextupole feed-down?).
- D1204 as its own session reproduces the D1203-session 12-04 fit's loss at its start state (same rows, same numbers).
- Two-day smoke fit, a few iterations: losses finite, BPM offsets move, both days' image losses reported.

## Open (not decided here)

- σ_n and W are my defaults; revisit after the smoke fit if the orbit term is far too strong or too weak.
- Whether the vertical sextupole offsets can be shared between days waits for the restarts.
