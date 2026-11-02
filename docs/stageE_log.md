# Stage E working log: adding the E331 (2026-05-01) runs to the state fit

Branch `stageE-e331` (from `stageD3-multirun` 0a939e3). Local only; Ryan pushes.
Resources (Ryan, 11-02): GPU 0 only, <= 64 CPU threads, <= ~250 GB RAM. GPU 1 is Ryan's.

## Decisions (interview 2026-11-02)

- Runs: the 12 paired two-bunch streaked runs 16021-16034 (16026 is empty; 16027 is its retake) + 16035 (TCAV off). 16019 (test scan, no L1 record) held out.
- Step windows from S2E sims of every E331 step, same agreement rule as D3, but up to two contiguous windows per run (under- and over-compressed side). Deep compression left out, as in D3.
- S2E injector beam regenerated at 2.1 nC (Impact-T, golden 2024-10-14 settings otherwise, golden ~3:1 drive:witness split) for the three logged laser separations.
- Laser delay per run = fitted session offset + (logged separation - 8.8 ps): PSDL 126.2 -> 8.8 ps, 127.2 -> 7.9 ps, 125.2 -> 10.3 ps (logbook XTCAV_analysis/E331_DAQ). Larger PSDL = less separation.
- TCAV calibration E331 fixed at 1035 um/deg (14.19 um/um), the 07:52 05-01 value from the logbook (~25 min before the first run). E300 stays at its dedicated 1219/1182.
- L2 scan gain per run. L2 reference per run anchored on its own BC14 BLEN peak (the E331 L2 base drifts 14 deg over the session).
- 16035: row-distortion reference for all E331 runs AND fitted as a TCAV-off target set.
- Cross-session variants (both): (A) one shared machine state, per session only cathode charge, laser-delay offset, TCAV voltage, vertical image scale; (B) separate machine states sharing only the image blur.
- Speed-up first. Allowed: fewer particles with a wider kernel, single precision, random step subsets. NOT fewer iterations. Accept only if the joint E300 window fit (J_win) reproduces within restart scatter (window TV +-0.03, phases +-0.2 deg, gain +-0.02).
- 3 restarts per fit arm. Image cut (min streak 0.6) on for all new targets.
- No plan write-up for the notebook; this log is the record.

## Log
- 11-02 more decisions (Ryan):
  - PSDL audit (agent, read-only): no code maps PSDL to the d2 knob, no model/dataset learned PSDL; d2 avg_t IS the separation. Wrong 1:1 note fixed in memory and in twobunch-s2e-rl sweep_params.py (commit 5cd01ef on dev/2026-10-13). Possible confound noted: twobunch results/4_daq_realism realism.py pairs 16032-16033 and 16034-16035 across PSDL changes.
  - E331 optics: DAQ has no S20 magnet / S19 / dipole readbacks. Use the 06:40 05-01 setup from the logbook (may have changed before the runs): LGPS 3011 -72.19 (Q5FF), 3311 -81.25 (Q4FF), 3151 99.23 (Q3FF), 3031 125.98 (Q2FF/Q0FF), 3204 -234.51 (Q1FF), 3091 -114.21 (Q0D), 3141 -87.70 (Q2D), 3261 168.05 (Q1D), 1910 125.91 (unmapped). Dipole unknown (Apr 26 spectrometer config: E 13, B5D36 16.00, Q0D/Q2D -159.04, Q1D 246.58); use nominal 10 GeV/c, image scale per session absorbs it.
  - E331 injected charge 2.15 nC (IN10 toroids 1.31x E300's 1.63 nC) = the surrogate box top -> WIDEN THE SURROGATE FIRST: charge <= 2450 pC, d2 delay 7.0-11.5 ps, L2 >= -49 deg (E331 scans run from ~14 deg before the BC14 peak to 0-3 deg past it, sim ~-47.7..-30); L1 and L2 top unchanged. Campaign = October wide-box size (250 injector LHS x 8 nested linac, ~2750 Bmad rows, ~12 h on 64 workers), half the linac draws in the E331 region (L1 -22..-17, L2 -48..-30). Order: E331 S2E window sims first, then the campaign. Fine-tune c_b3w_ema (same recipe as c_b3w).
- 11-02 speed-up so far (GPU 0): profile per 3-step chunk at 65k particles: flow 0.53 s, backward 0.90, track 0.20, KDE 0.09, row correction/blur/anchor 0.16. Pair noise between particle draws at the J_win state (with the fitted blur): 65k 0.017, 32k 0.028, 16k 0.036, 8k 0.067 TV; loss level 0.651 -> 0.655 at 16k. Iteration time (memory ~ N x chunk): 65k/3 27.6 s, 32k/6 15.1, 16k/12 8.7, 8k/20 6.2. At 16k the CPU row fits of off_row_shifts (scipy, ~56 ms/image) were 0.67 s of a 2.3 s chunk -> XTCAV_ROWFIT_WORKERS process pool + one batched implicit-gradient solve: 115 ms per 12 images, values and gradients bit-identical to the old code (scratch checks). 16k/12 + pool: 6.6 s per iteration (4.2x). Acceptance refit J_win_n16k (3 restarts) running.
