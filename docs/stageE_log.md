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
