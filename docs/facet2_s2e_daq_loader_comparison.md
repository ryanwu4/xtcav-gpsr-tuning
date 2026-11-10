# FACET2-S2E DAQ loader vs our machine-state setup (2026-11-09)

Ryan asked after the 11-09 FACET2-S2E meeting (notes: lab-notebook/projects/slac-rl/meetings/2026-11-09_facet2_s2e.md, with Sergei's slide "F2 live model vs. the FACET2-S2E DAQ loader: methods").

Sources:
- **Loader:** KirikaUeno/FACET2-S2E branch `reorganized` at bca9b04 (11-08 14:28; Ryan: the PR may be cancelled, this is the relevant branch). Five commits after 0d873ff, the merge base with main:
  - b9679d0 per-klystron RF, beam / L2 matching, injector feedback fix;
  - 3bc1b17 keep magnet fields through the energy feedback;
  - 16f5273 automatic L2 match and BC20 sextupole tuning;
  - 5802c41 Bmad 20260828 for 3D CSR;
  - bca9b04 the Twiss match also sets the lattice Twiss.
  It is cloned read-only in the session scratchpad.
- **Ours, simulations:** twobunch-s2e-rl campaigns and Bmad probes on FACET2-S2E 361671f (setLattice on the 2024-10-14 two-bunch baseline config, sim/bmad.track, split L2 topology since Stage F).
- **Ours, fits:** xtcav-gpsr-tuning run_stageE_fit.py; machine configs from the DAQ (twobunch-s2e-rl/scripts/xtcav_tier1_configs.py for E300, scripts/stageE_machine_configs.py for E331); S20 priors (run_stageE_fit.S20).
- **Numbers below:** from the E300 15673 and twelve E331 DAQ files, our campaign and probe records, and Tao on the 16FEB24 lattice.

## 1. What each DAQ holds

| | E300 15673 (04-15) | E331 (05-01, 12 runs) |
|---|---|---|
| nonBSA lists | LINAC_SBST, LaserS10/S20, S10, S10RF, S11, S19, S20, S20Magnets | LINAC_L2KLYS, LINAC_L3KLYS, LINAC_SBST only |
| Injector RF, IN10 / LI11 quads, bends, LI19, S20 magnets, movers | recorded | not recorded |
| Per-klystron L2 / L3 (PDES, PHAS, ADES, AMPL) | not recorded | recorded |
| L1 KLYS_LI11_11 SSSB_PDES | -18.03 | -18.03 in every run |

The branch uses the per-klystron path only when SBST + L2KLYS + L3KLYS are present, so E331 gets it and E300 falls back to one phase per linac. For E331 everything except the L2 / L3 RF falls back to design.

## 2. The branch, item by item: what it does, why, and how we differ

### 2.1 Energy reference: cavity feedback on the tracked beam, magnet fields held

- **What:** edit_energy_based_on_beam_all tracks the beam section by section (to BX0FBEG, BC11CBEG, ENDL2F, ENDL3F_2) and scales that section's gradients uniformly until the beam's mean energy is 125 / 335 / 4500 / 10000 MeV. In the injector only L0B is scaled, and the beam keeps its file energy (fix b9679d0: rescaling an Impact-T beam to the lattice P0C mismatched it and blew up the emittance). Bends keep their saved fields (treat_dipoles). Since 3bc1b17, quads, sextupoles, octupoles and correctors are field_master = T, so their fields stay at the EPICS values while P0C moves.
- **Result:** the beam sits at the bend energies and every magnet at its EPICS field, with P0C about 1 % above the beam. That is the machine's situation: the feedbacks hold the beam, the fields are not re-LEM'd in operation (Ryan 10-30).
- **Why it matters:** the reference particle feels no wakes. Without the feedback, setting each linac's lattice gain leaves the real beam below the bends. Without 3bc1b17, every DAQ magnet at BC14 / BC20 acted about 1.2 % too strong (Sergei's E320_17418 check).
- **Ours:** no beam feedback (trackBeam's centerBC14 / centerBC20 and energy asserts off in every campaign and probe). P0C equals the design energies, and the tracked beam is below them:

  | Point | Setpoint | Campaign rows (Stage F, BC20 block) | E331 Bmad probes |
  |---|---|---|---|
  | BC11 | 335 MeV | 331-332 MeV | |
  | BC14 | 4.5 GeV | 4.43 GeV (spread +-0.6 % across rows) | |
  | BC20 | 10.0 GeV | 9.85-9.86 GeV | prior state 9.846, full fit 9.803, 5 % cut 9.831 GeV; about 0.4 % spread over one state's 237 steps |

  So relative to the beam, all our magnets are 1-2 % too strong: the S20 magnets held in kG, and the linac quads whose K1 follows the design P0C.
- **Consequences for us:**
  - **Dispersive orbits (largest, linear estimate eta x delta).** At the BC20 sextupoles, design eta_x is -0.31 / -0.28 / +0.18 / -0.38 / -0.28 m (S1EL / S2EL / S3ER / S2ER / S1ER). That puts the centroid 4-7 mm off axis, moving about 2 mm over a scan, against a +-0.75 mm mover box (tails +-1.5 mm; operational 1-200 um). The sextupoles then feed down quadrupole and dipole fields that the machine's beam does not see. BC14 has the same kind of offset.
  - **BC14 compression.** For a chicane T566 ~ -(3/2) R56, so a -1.5 % beam has R56_eff ~ (1 - 3 delta) R56, about 4-5 % larger. That shifts the compression phase by roughly 1-2 deg (rough).
  - **The fitted state moves the BC20 energy** (prior -1.5 %, full fit -2.0 %): another lever for the fit through sextupole feed-down.
  - **The S2E golden baseline was optimized in this same frame.** It has asymmetric sextupoles (S1ER 805 vs S1EL 2089 kG, S2ER -2049 vs S2EL -3954), movers of 0.1-1.5 mm and energy offsets of L2 -6.8 / L3 +11.7 MeV, while the machine runs symmetric sextupoles (1400 / 1400, -3200 / -3196). This may be why Bmad matches E331 better at the golden sextupoles than at the readbacks (1.29 vs 1.64, 11-06).
  - **Our hybrid is inconsistent in the FF.** The Cheetah segment references the beam to 9.999 GeV, so the -1.7 % shows up only as a centroid delta: a shift along the energy axis, which the image anchoring removes. The linear FF quads act on it as designed. In the Bmad probes the FF quads act about 1.7 % strong. This is a small surrogate-vs-Bmad difference.

### 2.2 BC20 sextupole x-offset tuning (16f5273)

- **What:** tune_bc20_sextupole_offsets fits the x offsets of S1EL / S2EL / S2ER / S1ER within +-2 mm (L-BFGS-B from zero) to minimize eps_nx^2 + eps_ny^2 at ENDBC20. It tracks a 2000-particle subset of the BEGBC20 beam without collective effects. The fitted offsets replace the DAQ mover readbacks (the mover zero is unknown). E320_17418: eps_nx at ENDBC20 163 -> 14 um.
- **Why:** offsets feed down quadrupole and dipole fields that cancel the chicane's residual dispersion for the actual beam (energy spread, chirp, energy relative to P0C). This is the knob operators use.
- **Ours:** the movers are fitted to the XTCAV images, centred on golden 0 with sigma 0.75 mm. They are never tuned for dispersion and never loaded from the DAQ. E300 readbacks through the loader's map: x +0.99 / -0.01 / +0.18 / +3.44 mm, y -0.05 / -0.17 / -0.97 / -1.07 mm for S1EL / S2EL / S2ER / S1ER, so S1ER x is outside our box.
- **Caveats:**
  - "Minimum projected emittance after BC20" is an assumption about what the operators optimized. For E331 they may have tuned for two-bunch spacing or the plasma entrance instead.
  - In the branch the tune runs after the feedback, so it corrects chirp / energy-spread dispersion only. In our frame the movers would also have to fight the 4-7 mm energy-deficit orbit.

### 2.3 Injector: Twiss match at PR10571, L0A energy, S11 readbacks

- **Twiss match:** twiss_match_beam rescales the input beam so that the loaded optics map it onto the golden injector Twiss at PR10571. set_lattice_twiss does the same for the lattice Twiss.
  - Why: operations match at PR10571, so the beam entering the linac is golden whatever the injector-quad readbacks are. Sergei's 2024-12-11 Impact-T beam would arrive at BMAG ~10 in the DAQ optics, and its emittance would grow ~100x along the linac.
  - Ours: no re-match; our IN10 quads are the baseline config. That config is matched to its own kind of Impact-T beam: probe BMAG vs golden at BEGBC20 is 1.4 / 1.4 for the drive and 2-5 for the witness, not ~10. The E300 BDES differ from the baseline by 1.3-23x, and QE10525 has the opposite sign. Not loadable for E331 anyway.
- **L0A energy from the QA10361 / 71 fields:** assumes they are LEM'd to design K1, so field / K1_design gives the energy the operators set them for (65-70 MeV for BEAMPHYS 14438, vs 87.5 MeV from the ADES split). Ours: Impact-T sets it.
- **LI11 quads:** BACT instead of BCON (BCON is the saved configuration and can be 10-20 % off).

### 2.4 Virtual L2 match (b9679d0, automatic since 16f5273)

Q11401-Q12401 (not in the DAQ) are refit, K1 within 0.5-2x and regularized, so that the golden PR10571 Twiss reach LI13BEG with the design Twiss. The recorded QM11358 / 62 / 93 alone leave BMAG 4.6 / 5.4 in L2. Ours: design L2 quads plus the baseline LI11 quads, consistent by construction. This mainly affects transverse emittance growth, little of the longitudinal phase space.

### 2.5 Per-klystron L2 / L3 RF (b9679d0)

- **What:** phase = LI<s>:SBST:1:PDES + KLYS PDES, set values ("the SBST PHAS readbacks are not usable"). Voltage proportional to AMPL, scaled per linac to the design gain. A klystron is off if AMPL <= 0 or PHAS = -10000. The resulting vector-sum phase is stored in tao.daq_rf.
- **Ours:** split topology, with LI11 on crest (as on E331: 11-4..11-8 PDES 0 on a 0 sub-booster) and LI12-14 at one phase psi; uniform gradients; the absolute phase anchored per run on the BC14 BLEN peak, plus a fitted session offset (prior N(6, 2)), per-run shifts and scan gains.
- **What I find with the loader's recipe on all 12 E331 runs:**
  1. **The on / off rule turns off the BC14 energy feedback.** 14-4 and 14-6 read PHAS = -10000 for most of the scan, so the rule drops them. Probably the slide's "differ on active status of klystron amplitude / phase in feedback". The pair swings from +-30 deg to +-148 deg about the LI14 sub-booster over a scan, from accelerating to decelerating. With the pair off, the effective phase moves 0.85 deg per scan degree. With it on (AMPL > 0 as the only rule), 0.92-0.97, which agrees with our beam-based per-run scan gains (mean 0.89 for the full fit, 1.07 for the 5 % cut).
  2. **Even with the pair on, the AMPL-weighted energy sum is not flat.** Sum AMPL cos(phi) rises 3-15 % over a scan, more for scans further off crest. The BC14 dispersive BPM (LI14 801) shows no trend (+-1 mm scatter; runs 16022 and 16030 checked). So the AMPL weights, or the set of klystrons on beam time, are wrong. The live model uses TACT beam code 10 plus a bad list; TACT is not in the DAQ. A crest-referenced pair holds the energy better (2-4 %), but gives 0.4 deg per scan degree, which the beam-based gains rule out. So the pair rides on the sub-booster, as the loader assumes.
  3. **The absolute L2 phase from set values drifts against the beam.** Our BLEN-anchored phases sit a median +7 deg from the DAQ effective phase (5 % cut fit; full fit +7.6). The offset falls smoothly across the session: +11.5 deg (16021), 11.0, 9.1, 7.5, 8.3, 6.7, 7.4, 4.7, 2.7, 2.3, 1.3, -0.3 (16034). It tracks the LI14 and LI11 sub-booster PHAS - PDES (r = +0.98 / +0.99), but those move only 2.4 / 0.6 deg, and both are monotonic in time. It does not track L1, laser separation or charge (|r| < 0.4). So it is a slow drift of the beam's RF phase that the readbacks only partly see. A set-value loader would be up to ~12 deg off within one E331 session. Per-run beam-based anchoring, which we do, stays necessary.
  4. **L3:** 24-26 of 38 klystrons on, effective phase +0.1..+0.2 deg (on crest), matching our L3PhaseSet 0.

### 2.6 L1 phase

The loader takes KLYS_LI11_11 SSSB_PDES, which is -18.03 in every E331 run. The actual phase under the BC11 BLEN feedback (FB_FAST_PACT) is -19.0 to -21.2 depending on the run, following the logbook settings of -18 to -21. So the loader's L1 would be 1-3 deg off per run. We use the PACT readback, plus a fitted session offset and per-run shifts.

### 2.7 Already consistent, or minor

- **FF / spectrometer supply map:** ours since the 11-03 Q0D / Q2D fix. Q2FF is on supply 1910 in the loader and 3031 in ours: 125.91 vs 125.98 kG, negligible.
- **Lattice:** FACET2-16FEB24 in both; the live model uses 28JAN2026.
- **Other:** equal gradient within a klystron; upstream correctors off; bends within 0.3 % of design (E300 DAQ: DL10 0.125, BC11 0.334-0.336, BC20 10.0 GeV).
- **Bmad version:** the branch pins Bmad 20260828 for 3D CSR. Our probes run the bmad-qpad-dev env.

## 3. What this suggests (cheapest first)

1. **Bmad A/B on the energy reference.** Rerun the E331 prior-state (and 5 %-cut) probe with the beam held at the bend energies. Two versions:
   - (a) FACET2-S2E's energy assert (centerBC14 / centerBC20). This shifts every particle's energy at BEGBC14 / BEGBC20 by the same amount: no chirp change, but it centres the orbits. About 1.3 h of CPU (60 workers) per state.
   - (b) The branch's cavity feedback with fields held. The gradients are rescaled, so the chirp changes as on the machine. The sequential tracking costs about 4x per row, and it would have to be ported into our tracking.

   Compare the Bmad image distance to the measured images, and the beam at the BC20 sextupoles.
2. **If (1) moves the Bmad match:** every training row carries the deficit, so a campaign with a beam-energy feedback (and held fields) comes before further surrogate fits.
3. **L2 RF model:** per-klystron phases with the feedback pair on give the right scan slope. The absolute phase still needs per-run beam-based anchoring. The klystron complement (which klystrons are on beam time) is not recoverable from the DAQ alone; the BC14 energy hold is a constraint that could fit it.
4. **Worth telling Sergei** (Ryan's call):
   - the PHAS = -10000 rule turns off the BC14 feedback pair;
   - SSSB_PDES misses the per-run L1 settings (PACT has them);
   - the set-value L2 phase drifts ~12 deg against the beam over the E331 session.

Side note: reading the BC20 dispersion with qs.initializeTao in the shared FACET2-S2E_361671f worktree rewrote its gitignored beams/activeBeamFile.h5 (16:42). The Bmad probes use per-worker scratch files with random names (sim/bmad.make_tao, randomizeFileNames=True), so no running job read it.
