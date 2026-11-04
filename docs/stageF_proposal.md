# Stage F proposal: elog-informed S2E recalibration, new campaign and surrogate retrain for GPSR XTCAV fitting

Status: DRAFT v3 (2026-11-04 ~08:40), for Ryan. v2/v3 add the Phase 0 results (section 4a). The Phase 0.5 gate fails for E331 on the BLEN-plateau anchor (separation 1.7-4.1x measured, median 2.4), but one ~-6 deg L2 anchor shift per run closes it (ratio mostly 0.9-1.1), consistent with the beam-based L2 phase offset: the E331 gap is an anchoring problem. Section 6 has the revised recommendation. v1 folded in both review rounds:
- the operations elogs: "2-bunch - spring 2026" (4/09-4/17, covers E300) and "Two-bunch development" (4/22-5/1, ends on the E331 day);
- the E300_DAQ / E331_DAQ notes;
- the SLAC F2 live model and FACET2-S2E code;
- the DAQ files.

Reports are in the scratchpad: elog_review/review.md (round 1, first elog) and review2.md (round 2, second elog + live model + DAQ). Phase 0 work and the assumptions made while Ryan was offline are logged in docs/stageE_log.md and section 7 below.

## 1. Why

Stage E (adding E331 to the state fit) stalled on a physics gap, not a fitting problem:
- At nominal settings the surrogate and Bmad agree (0.66-1.26 per run), but both put the drive-witness separation 2.7-9.7x above the measured one on the E331 window steps. The S2E separation minimum sits 4.5-9 deg late in L2; the slope ratio after aligning minima is 1.3-2.5.
- E331 image fits fall into a "witness out of view" basin (per-run TV 0.85-1.49 vs E300 0.59-0.70).
- A separation-only probe matches the measured curves only by pushing charge to the box top (2.42-2.56 nC vs 2.15 nC measured), shortening the delay 0.5-1.2 ps and moving the BC20 sextupoles -5..-9 sigma.

The elogs and the DAQ show several upstream assumptions are wrong or unverified.

## 2. Observations (corrected after two reviews)

Conf.: H high, M medium, L low. "Model" = current S2E / CNF assumption. Sources are in the review reports.

### 2.1 Injector

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| Split at the gun | 3:1 setting (UVWP 34, PSWP 27 deg); E300 4/15 am 0.442 / 1.155 / 1.605 nC; E331 5/1 0.593 / 1.548 / 2.088 nC -> drive_fraction 0.72 both | 0.75 | W 0.27-0.28 vs 0.25 | H |
| Screen witness fraction | clean lobes 0.33-0.36 both sessions | - | excess over the gun split common to both; E300 has no BC11 loss -> not collimation; cause open | M |
| "Separation [ps]" labels | drive Schottky extinction phase with the witness re-zeroed at 0 (4/11); E300 "13 ps" (PSDL 123), E331 "8.8 / 7.9 / 10.3" | E331 uses the labels as cathode delays; E300 golden 9.0 | labels are not delays; extinction scatter +-1-2.5 deg; PSDL <-> delay drifts ~2 ps mid -> late April; PSDL step ~0.7 ps/unit at the cathode (not 1, not the logbook -0.9 / +1.5) | H |
| TCAV0 separation (bunch frame, daily cal) | E331 PSDL 126.2: 1974 / 2002 um (+90, 4/29 / 5/1) = 6.6-6.7 ps; E300 era PSDL 123: 7.9-9.7 ps (4/15 corrected 9.0-9.2; the earlier 7.48 was a mixed-calibration artefact) | 8.8 ps beam: 7.32 ps peak-to-peak; golden 9 ps: 7.34 | E331 model +6-10 %; E300 model 7-24 % short (calibration-scale degenerate, see next row) | M |
| Separation / witness sigma_z (calibration-free) | E300 era 5.1-6.3; E331 3.76 (W), 2.29 (D) | golden 5.51; E331 5.12 / 3.36 | E300 consistent; E331 model ~30 % too much separation for its bunch length | H |
| Bunch lengths (fit width vs fit width) | 2.1 nC W 518-548 / D 846-905 um; 1.6 nC W 419-455 / D 712-786 um | E331 W 429 / D 654; golden W 400 / D 592 | E331 W x1.24 / D x1.33; 1.6 nC W x1.05-1.14 / D x1.20-1.33; real lengthening 1.6 -> 2.1 nC is 3x the model's; CNF sigma_t box +-2 % | M |
| Gun launch phase | witness Schottky phase +20 deg | witness centroid ~29 deg after zero field (box +-0.5) | ~7-11 deg lower if conventions match | L-M |
| Solenoid (E300) | SOLN_IN10_121 0.395 | 0.39, box +-0.5 % | 0.8 % outside | H |
| Injector matching quads (E300) | QA10361/71, QE10425/41/511/525 far from the baseline | baseline | transverse sizes only | M |

### 2.2 L0B, DL10, BC11, L1

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| L0B phase | -13.0 deg in both sessions (KLYS_LI10_41_SFB_PDES; cavity PACT -13.00 in all runs), same convention as the golden -15 | -15, box -15.5..-14.5 | 2 deg (~0.5 deg of L1-equivalent chirp, ~0.3 MeV DL10 D-W) | H |
| D-W energy at BC11 (single-bunch BPMs) | +14.2 MeV (4/23 1.6 nC), +11 (4/11), +8 (4/28 2 nC) | not computed (Phase 0.4) | through abs(R56) ~45 mm: 1.1-1.9 mm vs ~2.1 mm injector separation; sets the post-BC11 separation s1 | H that it matters |
| L1 within a run | BC11 BLEN, BC11 and DL10 energies flat (BLEN feedback); L1 PACT follows the L2 scan (E331 +0.02..+0.085 deg/deg, E300 -0.09..-0.17) | fits: per-run constant L1 (right); S2E window sims: per-step PACT deltas (spurious L2-correlated L1 ramp; steepens E300 S2E slopes ~10-16 %) | remove the ramp from S2E sims | H |
| L1 absolute | operators: absolute SCP phases jump by up to tens of deg between days | session offset + per-run shifts | structure right | M |
| BC11 losses | E300 none; E331 3-13 % rising with L1 (-18 -> -21) = energy collimation; collimators used against a drive tail | none (CNF transmission ~1); S2E collimation only at BC20 | E331 drive loses ~0.1-0.25 nC at BC11 (assumed off the drive) | M |
| Laser heater | on both sessions (PMTR_HT10_950 ~2.5); witness-only on 4/23 (inferred for 4/15 / 5/1) | off | witness slice energy spread missing; S2E has addLHmodulation | M |

### 2.3 L2, BC14

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| L2 topology | L2_PHASE.MKB moves LI12-14 SBST only; K11_4..8 at SBST 0 + PDES 0 (crest) in E331 (nonBSA_List_LINAC_L2KLYS); 14-4/14-6 = BC14 energy-feedback pair (half-angle 0..173 deg); K14_3 off | FACET2-S2E: one phase and one uniform gradient for K11_4..K14_* (overwrites the design K14_4/5 feedback pair) | vector-sum gain 0.90-0.93 per scan degree (not ~0.8) | H |
| Beam-based L2 phase (E331) | holding L2 energy constant on non-saturated steps gives an SBST-to-beam offset drifting +17 -> -2 deg over the session, and an equivalent single L2 phase at the BC14 plateau of -26 +- 2 deg (variants -23..-31) | S2E anchor -33 deg | if K11 is on crest, the S2E needs ~37 % more L2 chirp to compress the drive and has ~28 % more chirp per scan degree: the direction of the fitted gains < 1 and of the slope gap | M (assumes K11 on crest, AMPL ~ energy gain) |
| BC14 peaks | saturated plateau = drive, more negative secondary = witness; spacing grows with BC11 and the delay: "13 ps" BC11 7500 ~4 deg, 10000 6.9 deg; "11 ps" 7500 ~3.5, 10000 ~5-5.5, 15000 ~8; 2 nC late April unresolved / 2.0 / 4.4 deg at 6000 / 9000 / 12000; E300 15668 5.75 deg | anchor on the plateau | anchor correct; the spacing is a calibration-free target for s1 | H |
| E300 L2 basin | all three runs end on the drive peak (64-88k counts); 15668 witness bump where the 10-deg-drifted witness peak should be | - | consistent | H |

### 2.4 BC20, FF, spectrometer, XTCAV

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| Sextupole strengths | E300 S1EL 1400 / S2EL -3200 / S3EL -1150 (= centres of the operators' scans); E331 unknown | box S1EL 1881-2298, S2EL -4350..-3559, S3EL -1197..-979 | E300 outside; E331 assumed ~E300 (guess) | M (E300), L (E331) |
| Sextupole movers (E300) | setpoints = the 4/13 LPS candidate (-0.34 .. -0.97 mm) | fitted, box +-0.75 mm | partly outside | M |
| Q6E (E300) | -145 ("tuned") | -142.27 | 1.9 % | H |
| FF optics | 5/1 06:40 values = E300 4/15 BACTs (same 50 cm IPWS1 solution); delivered beta* 1.4-2.7x design on 4/28 | design | image widths only | M |
| Spectrometer mapping / B5D36 | live model and experiment.py: Q0D <- 3141, Q2D <- 3091, Q2FF <- 1910 (v2 swap right); 5/1 spectrometer images IPWS1 best at ~9.5 GeV; April-26 config not the 5/1 state | v2 mapping, 10 GeV/c | B5D36 within the nu_y prior | M |
| XTCAV calibration E331 | one printout, 1035 um/deg; refs ~1150 (22 MV), E300 mean 1200.5 | fixed 1035 | E331 streak scale possibly 5-15 % off | M |
| XTCAV +-90 asymmetry | larger sign alternates even within one day (4/16: 3 x -90, 3 x +90); E331 pairs 0.85-1.49 | one calibration per session, model D-W offsets only | sign- and state-dependent bias of tens of um on single-sign runs; logged 70-100 um D-W orbit offsets | M |
| Live model | sets only L2/L3 klystrons and quads (never L0/L1, bends, sextupoles) | - | no guidance on L1 anchor or B5D36 | H |

## 3. Diagnosis

The XTCAV separation comes out of a chain:
1. injector separation s0, and its ratio to the bunch length;
2. the D-W energy difference entering BC11, set by L0B (-13, not -15), L1, the gun phase, the delay, the bunch lengths and beam loading;
3. the post-BC11 separation, s1 = s0 - abs(R56) dE/E;
4. the L2 chirp acting on s1 in BC14 (vector sum of K11 on crest plus the scanned LI12-14);
5. BC20 / FF / spectrometer;
6. the XTCAV streak scale.

Because s1 is a difference of comparable numbers, small upstream errors move it by tens of percent, and both the separation-minimum offset and the slope ratio follow. On the evidence, three things fit the Stage E gap together:
- the S2E needs ~37 % more L2 chirp to reach the BC14 plateau than the machine;
- the S2E has ~28 % more chirp per scan degree;
- the E331 injector carries too much separation for its bunch length.

The probe's charge-to-the-ceiling solution is the surrogate faking these with the only levers it has.

## 4. Plan

### Phase 0: S2E recalibration against the elog (CPU; started 11-04 night, see section 7)

| Step | Model computation | Target | Sets |
|---|---|---|---|
| 0.1 L2 vector sum | S2E with K11_4..8 on crest, LI12-14 scanned, uniform gradient rescaled to the same energy; BC14 per-bunch compression vs L2 | machine equivalent plateau phase -26 +- 2 (E331); BC14 W-D peak spacing vs BC11 at "13 ps" and "11 ps" (E300 era) and 15668's 5.75 deg | whether the L2 topology alone closes the chirp gap |
| 0.2 Per-bunch DL10 / BC11 energies | Bmad single-bunch tracks (each bunch at its real arrival phase) at L0B -13 and -15 | D-W at BC11 +8..+14 MeV; DL10 balance within ~0.3 MeV | effective L1 / L0B consistency |
| 0.3 Injector | Impact-T over delay x laser sigma_t (x gun phase) at 1.6 and 2.1 nC; peak-to-peak and fit widths at the TCAV0 location | calibration-free sep / sigma_z (W and D) per session, then absolute TCAV0 with the day's cal; E300 solenoid 0.395 | delay and pulse lengths per session |
| 0.4 Gun convention | Impact-T Schottky scan (witness-only, drive-only) | witness extinction at 0 with operation at +20 deg | gun phase |
| 0.5 End to end | S2E with all corrections (no L1 ramp, L0B -13, L2 topology, delay / sigma_t from 0.3) for 2-3 E331 runs and the 3 E300 runs | measured separation vs L2 curves and minimum positions; XTCAV operating-point separations | go / no-go for the campaign |

S2E changes, kept in local branches or Stage F scripts:
- L2 topology: K11 fixed at its own phase, default crest.
- No per-step L1 ramp.
- L0B from the DAQ.
- Witness-only heater as an option.
- BC11 collimation as an option.
- Solenoid / Q6E from the DAQ (E300).

### 4a. Phase 0 results (11-04 night, unattended; details in docs/stageE_log.md)

| Step | Result | Verdict |
|---|---|---|
| 0.1 BC14 drive phase | model drive compresses at phi_eq -33.4 +- 0.1 in every E331 run; insensitive to topology, L0B, L1, delay, injector length (0.4 deg) and wakes / CSR (0.3 deg); machine -25.8 +- 1.2 if K11 is on crest, ~-32 if K11 is phased like LI12-14 | offset maps onto the unknown K11 phase (or a ~36 % larger BC14 R56); anchoring on the plateau absorbs it; question for Ryan |
| 0.1 BC14 W-D spacing | measured 0.9-10.3 deg (slope vs L1 -2.76 deg/deg); model 0.4-4.2 (slope -2.06) | model ~2.5-6 deg short; not fixed by any Phase 0 correction |
| 0.2 per-bunch energies | single-bunch D-W at BC11: model +9.5..+11.3 MeV (E331), +11..+15 (E300) vs elog +8..+14; DL10: model +0.75..+0.9 vs measured +0.06..+0.3 | BC11 OK; DL10 off by ~0.6 MeV (gun-phase signature?) |
| 0.3 injector | exact solves to TCAV0: E331 delay 8.16 ps, sigma_t W 1.86 / D 2.24 ps; E300 11.15 / 1.55 / 2.10 | E300 11.15 ps conflicts with its BC14 spacing (>= 18.6 deg vs 5.88; golden 9 ps gives >= 5.06) |
| 0.6 BC11 vs L1 | model witness BC11 compression L1 within ~0.5 deg of the elog L1 scans | L1 calibration OK; an effective-L1 offset is disfavoured |
| 0.5 E300 end to end | separation ratio 0.72-1.28 on 15668 / 15673 for both beams (15671 2.6, its measured separations are < 100 um); minima within +-1.75 deg | fine, as before (cannot tell 9 from 11.15 ps) |
| 0.5 E331 end to end | ratio 1.73-4.14 (median 2.41; old 3.50); minimum +0.5..+8.75 deg late (median 4.5); measured crossing lies 3.5-7.5 deg before the drive plateau, the model's within ~2 deg of it | GATE FAILS |
| 0.5b energy lobes | D-W energy-lobe offset on DTOTR2, model / measured 1.02-1.32 (median 1.2; ~1.37 with the notebook dispersion) vs time separation 1.8-4.5 (median 2.3); model offset falls ~-0.026 mm/deg in L2, measured flat | the energy offset is roughly right, the time separation is not: points at a too-large post-BC11 separation s1 (~0.95 mm model vs ~0.6 implied), which conflicts with the too-small BC14 spacing unless the witness's BC11 chirp also differs |
| 0.4 gun phase (reduced) | Impact-T scan -12..+6 deg: bunch lengths change <= ~10 % (shorter at lower phase); separation 0.113 ps/deg; D-W energy at L0AFEND +25 keV/deg | gun phase cannot supply the lengthening (longer pulses stay); degenerate with the delay for TCAV0; not the DL10 residual |

What the E331 failure says: the corrections that the elog motivated (L0B, L2 topology, no L1 ramp, TCAV0-matched injector) are real but small. The remaining E331 discrepancy has a specific shape: in the machine, the drive and witness cross in time 3.5-7.5 deg of L2 before the drive fully compresses in BC14, and the witness compresses 1-10 deg (growing with more negative L1) before the drive; in the model both happen within ~1-4 deg of the drive. With one linear chirp over both bunches, the crossing and the drive's full compression coincide, so the machine has either an extra D-W energy offset into BC14 (order +20 MeV, drive higher), or a drive with more residual BC11 chirp than the model. A campaign centred on today's S2E would encode this gap. Phase 0.7 below tests which knob can produce the shape.

### Phase 0.7 (added 11-04): S2E sensitivity around the Phase 0.5 state

One-at-a-time S2E scans of 16022 (-90) and 16029 (+90): L1 +-1.5 deg, delay +-0.75 ps, golden pulses, charge +-10 %, drive_fraction 0.66 / 0.78, L0B -15, wakes off. The scans are wide (+-4 deg past the measured range) and re-anchored post hoc on each variant's own drive BC14 peak. Outputs per variant: ratio, crossing-to-plateau offset, slope ratio, BC14 W-D spacing, energy-lobe offset. If one knob (or a pair) moves the crossing offset and the spacing toward the measurement with a plausible size, that sets the Phase 1 box centre. If none does, the missing piece is outside the knob set: BC11 collimation of the drive tail, laser-heater slice spread, the K11 phase / BC14 R56, or the L2 / L3 wake model.

Phase 0.7 result (11-04 07:35): over 12 knobs the separation ratio stays 2.1-4.0 and the crossing offset within -1.6..+2.5 deg (measured -4.75 / -7.0); only L1 -1.5 deg reproduces the BC14 spacing (4.72 / 9.90 vs 4.50 / 10.25); wakes off changes little. The gap is outside the knob set. Phase 0.7b (running): BC11 energy collimation of the drive tail (--bc11-cut), the one known E331-only feature S2E lacks.

Phase 0.7b and the free-anchor test (11-04 08:35): BC11 drive-tail collimation plus L1 -1.5 deg brings the ratio to 1.6 / 2.2 and matches the BC14 spacing and the energy lobes, but leaves the crossing offset. Letting one L2 anchor shift per run float instead closes the gap: with the Phase 0.5 settings all 12 E331 runs match (median ratio 0.77-1.24, mostly 0.9-1.1) once the model's drive BC14 peak sits 4.75-7.75 deg (median ~5.75) more negative than the measured BLEN plateau. This agrees with the beam-based L2 phase offset (7.6 deg in phi_eq if K11 is on crest). So the E331 problem is mainly the anchor: the machine's drive compresses ~6 deg of L2 early relative to the D-W crossing. **Revised recommendation:** anchor E331 on the beam-based L2 phase, or fit a per-session E331 L2 offset with a prior around -6 +- 2 deg from the plateau; then the campaign can proceed (pending Ryan's answer on K11 and on what the BLEN plateau is).

### Phase 1: new training campaign (~1-1.5 days on the full box)

Centre the boxes on the Phase 0 settings per session and widen what the data put outside today's box:

| Knob | Today (c_b3w2) | Proposed |
|---|---|---|
| d2 delay (cathode) | 7.0-11.5 ps | 6.5-12 ps |
| laser sigma_t | 1.147-1.193 ps (one for both) | +-25 % around the Phase 0 value; separate W/D if 0.3 needs it |
| gun phase | +-0.5 deg | +-6 deg around the recalibrated phase (if 0.4 maps it) |
| solenoid | +-0.5 % | +-2 % |
| drive_fraction | 0.66-0.80 | 0.64-0.80 (centre 0.72) |
| charge | 1350-2450 pC | 1400-2300 pC |
| L0B phase | -15.5..-14.5 | -17..-10 |
| L1 phase | -27.5..-16.5 | same |
| L2 | one L2PhaseSet | scanned LI12-14 phase + K11 fixed phase (crest +-10 deg) |
| BC20 sextupoles | golden +-10 % | S1 300-2300, S2 -1500..-4400, S3 -200..-2000 |
| sextupole movers | +-0.75 mm | +-1.5 mm |
| Q6E | fixed -142.27 | -141..-149 |
| heater (witness) | off | strength 0..nominal (or two levels) |
| BC11 collimation | none | off / E331-like cut |

Design: nested like widebox, ~400-500 injector points x 8 linac draws (~3500-4000 Bmad rows), half the linac draws in the recalibrated E300 / E331 regions; golden pairs; CSR and transverse wakes on; beams saved at BL11356, BL14888, BL20_4, XTCAVF; ~10 % held-out evaluation rows. With the full box (128 threads) the size is limited by Impact-T at the injector points.

### Phase 2: surrogate retrain (GPU, ~1 day)

- The conditioning vector changes, so retrain with the c_b3w2 recipe; warm-start from c_b3w2 where the shapes allow, otherwise from scratch.
- Acceptance on held-out Bmad rows in the E300 / E331 regions:
  - per-bunch centroid separation at XTCAVF;
  - the D-W energy offset;
  - BC14 per-bunch compression phases;
  - DTOTR2 image TV floors.
- Compare with c_b3w2 on the old box.

### Phase 3: fitting updates

- **Per-session priors from Phase 0:**
  - delay: E300 centred ~9-10 ps with +-1 ps; E331 TCAV0-matched with +-0.5 ps; PSDL steps ~0.7-0.85 ps/unit +-0.3;
  - sigma_t;
  - gun phase;
  - drive_fraction 0.72;
  - L0B -13;
  - solenoid / Q6E (E300).
- **L1:** per-run constant, as now.
- **L2:**
  - through the new topology, with per-run shift and gain kept;
  - anchor on the drive plateau, as now;
  - the per-run SBST-to-beam drift explains the plateau drift.
- **E331 XTCAV calibration:** fitted session nuisance (+-10 % around 1035). E300 keeps 1200.5.
- **Sign asymmetry:**
  - a per-session D-W transverse offset at DTOTR2 as a nuisance;
  - tested on the E331 +-90 pairs.
- **Carried over from Stage E:**
  - beam_frame rendering;
  - the model-free windows;
  - the optional separation term.
- **Fit order:** E300 alone (regression vs Stage D3 / E), then E331 alone, then joint A / B.

### Phase 4: validation

Held-out steps, the +-90 pairs, TCAV-off 16035, and the unused E331 SYAG spectra (D-W energy vs L2).

## 5. Data requests (for Ryan / the archives)

1. A TCAV0 shot or a Schottky scan at PSDL 127.2 and 125.2 on 5/1 (and the PSDL during 15668-15673).
2. Whether K11_4..8 were phased off crest (4/10 "beam-based Egains for LI11-LI12"); the L2 ENLDs, if archived anywhere.
3. PSWP on the 4/15 evening and 5/1; BC11 collimator positions on 5/1; heater energy and timing (witness-only?) on both days.
4. BC20 sextupole BDES (LGPS 2145, 2165, 2335, 2365, 2195, 2275) and mover positions, plus the solenoid and Q6E, on 5/1.
5. Any E331 XTCAV calibration DAQ.
6. The origin of the screen witness-fraction excess (0.33-0.36 vs 0.28 at the gun): known OTR / camera behaviour?

## 6. Risks and decision points

- **Phase 0.5 is the gate: it failed for E331 on the plateau anchor, and passes with a ~-6 deg anchor offset (11-04 08:35).** The recalibrated S2E still puts the E331 separation at 1.7-4.1x the measured one. Recommendation: hold the campaign until Phase 0.7 finds a knob (or a missing piece of physics) that produces the measured crossing-to-plateau offset and BC14 spacing; E300 alone could proceed (its curves match), but a campaign tuned to E300 only repeats Stage D3. Ryan's call.
- **K11-on-crest is an inference** (PDES 0, PHAS 0 +- 2). If K11 is off crest, the L2-chirp conclusion weakens. 0.1 tests its consequence directly through the BC14 peak position.
- **The gun-phase convention** may not map cleanly. Fall back to matching TCAV0 with sigma_t and the delay.
- **More knobs dilute the training density.** Keep the E300 / E331 concentration and test acceptance before fitting.

## 7. Assumptions made while Ryan was offline (11-04 night)

Filled in as Phase 0 proceeds. Each entry names the assumption, the reason, and what would change it.
- **F-A1, L0B convention.** L0B = -13 deg in both sessions is taken in the same convention as the S2E L0BPhaseSet. Reason: experiment.py feeds KLYS_LI10_41_SFB_PDES straight to L0BF PHI0, and the golden -15 is a "by eye" value. Would change if ops say the 10-4 PDES has an offset.
- **F-A2, L2 split topology.** K11_4..8 are on crest (PDES 0, PHAS 0 +- 2 in E331). L2 energy is held by rescaling the uniform gradient (a virtual feedback), not by the 14-4/14-6 pair. Would change if K11 was phased off crest (data request 2).
- **F-A3, single-bunch energies.** The elog's single-bunch BPM energies are compared with single-bunch Bmad tracks, each bunch kept at its real arrival phase. FACET2-S2E's modifyAndSaveInputBeam time-centres by default, so single-bunch files are shifted by the two-bunch mean and loaded uncentred. This assumes no feedback acts when one bunch is shuttered.
- **F-A4, injector grid.** drive_fraction 0.72 for both sessions. E300 solenoid 0.395, mapped linearly to the Impact-T scale (-0.395/1.6). E331 solenoid golden (not recorded). Gun phase golden (convention unmapped). Witness and drive laser pulse lengths varied separately, because the measured D/W length ratio (1.64-1.73) exceeds the model's (1.48-1.52).
- **F-A5, TCAV0 location.** TCAV0 numbers are compared at L0AFEND. L0B and the LH chicane change the separation by ~1 % and the lengths by <~5 % (review 1 A1).
- **F-A6, measured BC14 peaks.** The witness BC14 peak is the strongest local maximum (>= 3 % prominence) on the more negative-L2 side of the saturated drive plateau. The drive position is the plateau centre (>= 93 % of max). Saturation hides the true drive peak shape.
- **F-A7, injector solution.** The longer real bunches are attributed to longer laser pulses (E331 W 1.86 / D 2.24 ps, E300 W 1.55 / D 2.10 ps rms), with the gun phase held at golden. A lower launch phase (see 2.1, gun) could produce part of the lengthening instead, and the two are degenerate in the TCAV0 data. Resolving this needs the Impact-T Schottky scan (Phase 0.4) or the laser pulse-length logs.
- **F-A8, E300 sign pairing in the end-to-end comparison.** E300 sims use Bmad -V (= camera +90, 11-03 sign chain) and are compared with the real camera +90 shots; Tier-0 streak_sign +1 is taken as camera +90 (D3 naming note). The old value_match sims hold both Bmad signs; their Bmad -V rows are used.
- **F-A9, PSDL beams.** The E331 PSDL 127.2 / 125.2 runs use the TCAV0-matched beam with the cathode delay shifted by -/+0.75 ps (review 2: ~0.7-0.85 ps per PSDL unit). No TCAV0 shot exists at those PSDL values (data request 1).
- **F-A10, energy lobes.** The drive is the more intense of the two energy-gate bands on both sides. Real frames have no row correction. The model screen dispersion at DTOTR is ~52.5 mm against the notebook's 59.31 mm, so |dy| is compared in screen mm, which assumes the model dispersion is right; the 12 % difference would make the real energy offset ~12 % smaller.
- **F-A11, post-hoc anchoring (Phase 0.7).** Each sensitivity variant is aligned on its own drive BC14 int lambda^2 peak, not re-probed. This assumes the drive BC14 peak is the only L2 reference the machine data fix (the BLEN plateau, F-A6).
- **F-A12, gun-phase scan.** L0AF is held at the pinned golden reference when the gun phase moves (no re-phasing of L0A), and the bunch is not re-timed to the laser.
- **F-A13, bunch tags at long pulses.** At the matched pulses (sigma_t 1.86 / 2.24 ps, 8.16 ps apart) the injector's generation-time tagging moves ~72 pC of witness into the drive tag. Per-bunch model diagnostics (BC14 per-bunch peaks, chain, lobe truth) carry this; screen features do not.
- **F-A14, BC11 collimation model.** An idealised energy jaw at CE11334 removes the highest-energy fraction of the total charge (no betatron blur, no scattering, no wakes from the jaw). The high side is taken as the elog's "drive tail" (in BC11 the high-energy end of the chirped drive is its temporal tail); the loss fraction per run is set from the DAQ loss-vs-L1 trend (16022 ~7-8 %, 16029 ~11-12 %), bracketed by 4 / 8 / 12 %.
- **F-A15, free-anchor test.** One rigid L2 shift per run, fitted on the measured separation curve (RMS log-ratio over steps > 50 um, model floored at 5 um); the shift is a fit parameter, not a measurement. Its agreement with the beam-based phase offset is the evidence that it is physical.

## 8. Decisions from the 11-04 interview (Ryan, morning)

- **K11_4..8 normally on crest.** The ~6 deg E331 anchor offset therefore agrees with the beam-based L2 phase; option 3(b) adopted.
- **L1 readback can be off.** Absolute klystron phases drift between sessions and are not tagged reliably.
- **Image-relevant levers only.** The laser heater mainly acts transversely, so it is dropped.
- **Fits now (c_b3w2) and in the campaign** (commit 3c9ef41, queues stageF_gpu_queue_F3b_{0,1}.sh):
  - E331 session L2 offset N(+6, 2) deg on top of the per-run shifts N(0, 1);
  - E331 L1 session offset N(-1.5, 2);
  - E331 TCAV voltage (streak calibration) fitted with a 10 % prior;
  - image only (no separation term).
  - The shifted E331 windows (-40..-32 deg) stay inside c_b3w2's L2 box.
- **Campaign box approved as shown** (twobunch-s2e-rl branch stageF-campaign c1dd6f7, sweep set xtcav24f_l0bf_inj13f, config stageF_2026-11-04.yaml):
  - 39 knobs;
  - separate witness / drive sigma_t, delay 6.5-12 ps, charge 1400-2300 pC, drive_fraction 0.64-0.80, solenoid +-2 %;
  - L0B -17..-10;
  - S1 300..2300 / S2 -4400..-1500 / S3 -2000..-200, movers +-1.5 mm, Q6E -149..-141.
  - Dropped: heater, BC11 collimation, K11 phase, gun-phase widening.
  - Injector: 225 full-box LHS + 225 points in the Phase 0 region (sigma_t W 1.4-2.1 / D 1.8-2.5 ps, delay 7-11.5 ps, charge 1500-2250 pC, drive_fraction 0.68-0.76), 45 held-out test points.
  - Linac: 8 nested draws each, half in L1 -27..-16.5, phi_eq -48..-29; 25 % golden pairs. Totals 4,951 Bmad rows and 451 Impact-T runs.
- **E300 delay: wide prior 9-11.5 ps.**
- **L2 axis = the vector-sum phase phi_eq.** Ryan asked whether mixing topologies would confuse the surrogate. It would with the raw knob, but the RF kick after L2 is Re[Z exp(ikz)], so at equal phi_eq (fixed energy) old single-topology and new split rows describe the same longitudinal physics; only the energy profile along L2 (quad focusing) differs.
  - The campaign runs in split topology with L2PhaseSet = phi_eq (sim/bmad.apply_l2_split; live check: psi -56.00 / -47.58 / -40.00 / -34.00 at phi_eq -47.33 / -40 / -33.5 / -28.4, exactly the Phase 0 probe, energy held at 4.158 GeV).
  - Old rows pool on the same axis after a topology check: single-topology reruns of 16022 / 16029 at the Stage F settings vs the split scans on the phi_eq axis (scripts/stageF_topology_check.sh).
- **Phase 2 (retrain) plan:** train on the new campaign plus the old widebox / widebox2 rows in a union frame:
  - old rows: phi_eq = L2PhaseSet; witness / drive sigma_t = sigma_t_ps; Q6E = -142.271;
  - charge outside 1400-2300 kept by the union bounds.
- **Phase 3 (fits on the new surrogate):** E331 and E300 anchors re-expressed on the phi_eq axis (the machine's LI12-14 scan maps at 0.87 deg phi_eq per deg with K11 on crest; per-run gains kept); the same E331 session priors as above.
