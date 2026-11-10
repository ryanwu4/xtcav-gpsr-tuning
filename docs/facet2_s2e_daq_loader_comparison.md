# FACET2-S2E DAQ loader vs our machine-state setup (2026-11-09)

Ryan asked after the 11-09 FACET2-S2E meeting (notes: lab-notebook/projects/slac-rl/meetings/2026-11-09_facet2_s2e.md, with Sergei's slide "F2 live model vs. the FACET2-S2E DAQ loader: methods"). Sources:
- **PR #14 loader:** the slide only. PR #14 is not in the local checkout (FACET2-S2E main is at 88841b6 = PR #13); fetching it is a remote read, not done.
- **Local loader (pre-#14):** FACET2-S2E 88841b6, src/FACET2_S2E/simulators/bmad/experiment.py and docs/daq_settings.md.
- **Ours, simulations:** twobunch-s2e-rl campaigns and Bmad probes on FACET2-S2E 361671f (setLattice on the 2024-10-14 two-bunch baseline config, sim/bmad.track, split L2 topology since Stage F).
- **Ours, fits:** xtcav-gpsr-tuning run_stageE_fit.py; machine configs from the DAQ (twobunch-s2e-rl/scripts/xtcav_tier1_configs.py for E300, scripts/stageE_machine_configs.py for E331); S20 priors (run_stageE_fit.S20).

## What each DAQ actually holds

| | E300 15673 (04-15) | E331 16022 (05-01) |
|---|---|---|
| nonBSA lists | LINAC_SBST, LaserS10/S20, S10, S10RF, S11, S19, S20, S20Magnets | LINAC_L2KLYS, LINAC_L3KLYS, LINAC_SBST only |
| Injector RF, IN10 / LI11 quads, bends, LI19, S20 magnets, movers | recorded | **not recorded** |
| Per-klystron L2 / L3 (PDES, PHAS, ADES, AMPL) | not recorded | recorded: 14-3 off; 12 of 38 L3 klystrons off; LI11 klystrons PDES 0 on a 0 sub-booster (on crest) |
| L1 SSSB_PDES (11-1 / 11-2) | -18.03 | -18.03 |

For E331 the loader can therefore set only the L2 / L3 RF from the DAQ; everything else falls back to design. E300 has the full set.

## Row by row

| Item | Live model | PR #14 loader (slide) | Local loader (pre-#14) | Ours |
|---|---|---|---|---|
| Input | live set values (BDES, PDES) | one DAQ snapshot, readbacks (BACT) where recorded | mean over all shots of the scan (BDES / BCON / BACT mix) | per-run machine configs from the DAQ; E331 S20 from the 05-01 06:40 logbook printout; per-step L1 deltas from FB_FAST_PACT |
| Linac phases | per klystron, SBST + KLYS PDES | per klystron, SBST PDES + KLYS PDES, LI11 included | one phase per linac (L1 SSSB_PDES, L2 / L3 SBST_1 PHAS) | L1: E300 anchor from the dataset comment (-20), E331 median PACT readback, plus a fitted session offset (E331 prior N(-1.5, 2)) and per-run shifts. L2: split topology (LI11 on crest, LI12-14 at one phase psi); the absolute phase anchored on the BC14 BLEN peak, plus a fitted session offset (E331 prior N(6, 2)), per-run shifts and scan gains |
| Amplitudes | ENLD | AMPL x one fudge factor per linac (sum V cos phi = design gain) | not loaded; gradients scaled to 335 / 4500 / 10000 MeV | not loaded; uniform gradient scale to the setpoint + a fitted energy offset per linac (priors 0.6 / 8 / 11 MeV) |
| Klystron on / off | TACT beam code 10 + bad list | AMPL > 0 and PHAS != -10000 | all on | all on (E331 has 14-3 off, 12 of 38 L3 off) |
| Within a klystron | equal voltage per structure | equal gradient | equal gradient | equal gradient |
| Energy reference | design P0C at the linac ends, no wakes | the same, then a feedback on the tracked beam with wakes (P0C about 1 % above the beam) | design P0C, no beam feedback (optional `energy_edit_on_beam`) | design P0C, **no beam feedback**: trackBeam's centerBC14 / centerBC20 and energy asserts are off in every campaign and probe. See below |
| L0 | design | L0A / L0B from ADES / PDES | L0A / L0B from SFB_PDES / ADES (L0A -20 deg offset), voltages rescaled to 125 MeV at BX10661 | L0A in Impact-T (fitted phase offset input); L0B phase / energy fitted inputs (Stage F box -17..-10 deg; E300 SFB_PDES -13.0) |
| Quads | BDES of all | BACT where recorded, else design K1; Q11401-Q12401 refit (virtual L2 match) | IN10 BDES, LI11 BCON, LI19 851 / 871 BACT, S20 BACT incl. boost supplies | IN10 / LI11: the two-bunch baseline config (QE10425 -1.07, QE10441 1.32, QE10511 0.22, QE10525 +0.63 kG; E300 BDES -4.09, 5.82, 5.06, -4.41); LI19 851 / 871 and FF quads: fitted around the readbacks; spectrometer: E300 BACT, E331 logbook |
| Injector match | MRK0F fixer pins the Twiss at PR10571 | same Twiss at PR10571 (input bunch matched to golden) | none | none: the Impact-T beam's Twiss at PR10571 varies with the injector inputs |
| FF / spectrometer supply map | | | Q5FF 3011, Q4FF 3311, Q3FF 3151, Q2FF 1910, Q1FF 3204, Q0FF 3031, Q0D 3141, Q1D 3261, Q2D 3091 | the same since the 11-03 Q0D / Q2D fix (run_stageE_fit.session_setup); Q2FF on 3031 instead of 1910 (125.98 vs 125.91 kG, negligible) |
| Bends | design (TODO) | fields from the DAQ bend energies | design (dipole energies saved, used only with tune_dipoles) | design (E300 DAQ: DL10 0.125, BC11 0.334-0.336, BC20 10.0 GeV, so at most 0.3 % off) |
| BC20 sextupoles | design (TODO) | DAQ fields; x offsets tuned within +-2 mm | strengths LGPS BACT; movers SIOC ML00 AO (x: 552 / 502 / 517 / 567, y: 557 / 507 / 522 / 572) | strengths: fitted inputs centred on the 04-15 readbacks (E331: the 04-15 values, wide). Movers: fitted inputs centred on golden (0), sigma 0.75 mm, never loaded from the DAQ (E300 readbacks via the loader's map: x +0.99 / -0.01 / +0.18 / **+3.44** mm for S1EL / S2EL / S2ER / S1ER, y -0.05 / -0.17 / -0.97 / -1.07 mm) |
| Correctors | BDES | off by default | off unless correctors_coef != 0 | upstream off; the four FF correctors fitted in the MFFF frame (centred on the 04-15 readbacks) |
| Lattice | facet2-lattice, FACET2-28JAN2026 | older copy, FACET2-16FEB24 | FACET2-16FEB24 | FACET2-16FEB24 (same copy) |
| Beam | none | Impact-T bunch; wakes, CSR, ISR, space charge | as configured | Impact-T two-bunch beam from L0AFEND; CSR and transverse wakes on |

## What matters most for us

1. **Energy reference: our beam is 1-2 % below the bend energies; the machine's feedbacks hold it at them.** We set each linac's lattice gain to the setpoint; the longitudinal wakes then take the tracked beam below it, and nothing puts it back. Tracked mean energy (40 rows each of the Stage F and BC20 campaigns): BC11 331-332 MeV (setpoint 335), BC14 4.43 GeV (4.5), BC20 9.85-9.86 GeV (10.0), row-to-row spread +-0.6 %. E331 Bmad probes at BEGBC20: prior state 9.846 GeV (-1.5 %), from-scratch full fit 9.803 (-2.0 %), identified-directions fit 9.831 (-1.7 %); over the 237 steps of one state the spread is about 0.4 %.
   - **At the BC20 sextupoles** (design eta_x S1EL -0.31, S2EL -0.28, S3ER +0.18, S2ER -0.38, S1ER -0.28 m; Tao, 16FEB24 lattice) this puts the centroid **about 4-7 mm off axis** (linear estimate eta x delta), varying ~2 mm over a scan. Our mover box is +-0.75 mm (tails +-1.5 mm); the operational mover range is 1-200 um routinely.
   - **Possible links (not tested):**
     - the fits' strong pulls on the movers;
     - the PR #14 loader tuning the x offsets within +-2 mm;
     - Bmad matching E331 better at the S2E golden sextupoles than at the machine readbacks (1.29 vs 1.64, 11-06), if the golden settings were optimized on the same off-energy beam (likely, same code and energy reference; not checked);
     - the fitted states moving the BC20 energy (prior -1.5 %, full fit -2.0 %), which gives the fit another lever through sextupole feed-down.
   - **At BC14,** the -1.5 % deficit changes the chicane's effective R56 by roughly 3 delta R56 (about 4-5 %, a 1-2 deg shift of the compression phase, rough). That is only a fraction of the 7.6 deg between the DAQ vector-sum L2 phase (-25.8 deg, LI11 on crest) and where the model compresses (-33.4 deg), which our fits absorb with the BLEN anchor and the 6 deg session offset (Stage F proposal).
2. **Klystron complement.** E331 runs with 14-3 off and 12 of 38 L3 klystrons off, and holds BC14 with the 14-4 / 14-6 pair at -91 / +90 deg (Stage D2 log). PR #14's per-klystron phases and AMPL-based on / off would take these from the DAQ. We model one uniform phase per linac section plus a gradient rescale, and take the absolute L2 phase from the beam (BLEN) instead of the klystrons. With PR #14 one could test whether the per-klystron L2 removes the 6-7 deg offset.
3. **Injector quads and matching.** Our IN10 matching quads are the two-bunch baseline config, 1.3-23x the E300 BDES and in one case (QE10525) opposite in sign, and the beam's Twiss at PR10571 is not re-matched. PR #14 loads the readbacks but matches the input bunch to golden at PR10571, which Sergei found works best in fitting. If the baseline config's injector quads were tuned on its own Impact-T beam (not checked), ours is a lattice-to-beam match of the same kind. Not loadable for E331 anyway (no S10 data).
4. **Already consistent:** FF / spectrometer supply map (after our 11-03 fix), lattice copy, equal gradient within a klystron, upstream correctors off, bends within 0.3 %.

## Suggested checks (cheapest first)

1. **Bmad A/B with the energy at the feedback points held** (FACET2-S2E's virtual feedback, trackBeam centerBC14 / centerBC20 with the energy asserts): rerun the E331 prior-state and 5 %-cut probes with BC14 and BC20 held at 4.5 / 10.0 GeV and compare the image distance to the measured images. 1.3 h of CPU (60 workers) per state; no GPU. The assert shifts every particle's energy by the same amount (no chirp change), so it is an approximation of the machine's feedback; PR #14's amplitude rescale is the fuller version.
2. **Fetch PR #14** (remote read) to compare its per-klystron L2 / L3 and its beam feedback line by line, and to port them into our tracking for a probe test.
3. If (1) moves the Bmad match: every training row carries the deficit, so the surrogate would need a campaign with a beam-energy feedback before the fits can use it.

Side note: reading the BC20 dispersion with qs.initializeTao in the shared FACET2-S2E_361671f worktree rewrote its gitignored beams/activeBeamFile.h5 (16:42). The Bmad probes use per-worker scratch files with random names (sim/bmad.make_tao, randomizeFileNames=True), so no running job read it.
