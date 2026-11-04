# Stage F proposal: elog-informed S2E recalibration, new campaign and surrogate retrain for GPSR XTCAV fitting

Status: DRAFT v0 (2026-11-04), for Ryan. Written after two review rounds of the operations elogs ("2-bunch - spring 2026", 4/09-4/17, covers E300; "Two-bunch development", 4/22-5/1, ends on the E331 day), the E300_DAQ / E331_DAQ notes, the SLAC F2 live model code and new DAQ checks. Review reports: scratchpad elog_review/review.md (round 1) and review2.md (round 2). Working log: docs/stageE_log.md.

## 1. Why

Stage E (adding E331 to the state fit) stalled on a physics gap, not a fitting problem:
- At nominal settings the surrogate and Bmad agree with each other (ratio 0.66-1.26 per run) but both put the drive-witness separation 2.7-9.7x above the measured one on the E331 window steps; the S2E separation minimum sits 4.5-9 deg later in L2 than the real one, and the slope ratio after aligning minima is 1.3-2.5.
- E331 image fits land in a "witness out of view" basin (per-run TV 0.85-1.49 vs E300 0.59-0.70). A separation-only probe can match the measured separation curves, but only by pushing charge to the surrogate box top (2.42-2.56 nC requested vs 2.15 nC measured), shortening the delay 0.5-1.2 ps and moving the BC20 sextupoles -5..-9 sigma.
- The elogs now show how the beams were actually prepared and measured, and several of our assumptions are wrong or unverified. The ones that matter most sit upstream of BC14, where the separation is set.

## 2. What the logs, the live model and the DAQ say

Confidence: H high, M medium, L low. "Model" = current S2E/CNF assumption.

### 2.1 Injector

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| Charge split at the gun | 3:1 setting (UVWP 34 deg, PSWP 27 deg); E300 day W 450 / D 1200 / both 1600 pC; E331 day W 0.593 / D 1.548 / both 2.088 nC | drive_fraction 0.75 (W 0.25) | real W 0.27-0.28 | H |
| Screen (DTOTR2) witness fraction | clean-lobe 0.33-0.36 in both sessions (E300 15668 0.33; E331 16022 0.36, 16033 0.34; +90 runs higher) | - | excess over the gun split is common to both sessions, so not BC11 collimation; cause open (instrumental or downstream) | M |
| "Separation [ps]" labels | operators' convention = drive Schottky extinction phase with the witness re-zeroed at 0 (4/11); E300 "13 ps (123 ps PSDL)", E331 "8.8 / 7.9 / 10.3" | used as the cathode delay for E331 (8.8 / 7.9 / 10.3 ps); E300 golden 9.0 ps | the labels are not delays; extinction differences scatter +-2.5 deg at fixed PSDL; PSDL <-> label drifts between days | H |
| Injector separation (TCAV0, bunch frame, each day's calibration) | E331 PSDL 126.2: 4/29 1974 um, 5/1 2002 um (+90) = 6.6-6.7 ps (~6.9 ps +-90-corrected); 1.6 nC config 7.1-7.5 ps; E300 morning 7.48 ps (image internally inconsistent, +-20 %) | E331 8.8 ps beam: 7.32 ps peak-to-peak at L0AFEND; golden 9 ps: 7.34 ps | E331 model ~6-10 % long -> TCAV0-matched cathode delay ~8.0-8.4 ps at 126.2; E300 consistent (+-5 %) | M |
| Bunch lengths at the injector (asymmetric-Gaussian fit widths) | 2.1 nC W 518-548 / D 846-905 um; 1.6 nC W 419-445 / D 712-730 um | fit widths E331 W 429 / D 654; golden W 400 / D 592 | real E331 W x1.24 / D x1.33; 1.6 nC W x1.05-1.11 / D x1.20-1.23; real lengthening 1.6 -> 2.1 nC is 3x the model's; CNF sigma_t box +-2 % | M |
| Gun launch phase | witness Schottky phase set to +20 deg (red line) | witness centroid launched ~29 deg after zero field (theta0 -60.7), CNF box +-0.5 deg | if conventions match, real witness ~7-11 deg lower; drives gun compression of the separation (real TCAV0 / Schottky ~0.72 vs model 0.83), bunch lengths, D/W energies | L-M (convention unverified) |
| Injector emittance | W 3.9 / D 4.4-5.2 um (quad-scan fits) | 90 % core W 1.9 / D 2.2; full rms W 4.1 / D 6.6 | definition-dominated; second order | L |

### 2.2 L0B, DL10, BC11, L1

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| L0B ("10-4") phase | toggled -13 <-> -10 deg to balance DL10 energy (D-W within 0.3 MeV) | L0BPhaseSet -15, box +-0.5; DL10 balance never checked | convention unknown; use the DL10-balance criterion | M |
| D-W energy at BC11 (single-bunch BPMs) | +14.2 MeV (4/23, 1.6 nC), +11 MeV (4/11), +8 MeV (4/28, 2 nC) | never computed | with BC11 abs(R56) ~45 mm this is a 1.1-1.9 mm shift vs a ~2.1 mm injector separation: the post-BC11 separation is a difference of large numbers and sets the separation-vs-L2 slope in BC14 (sensitivities: d s1/d s0 ~0.5; ~60 um of s1 per deg of L1) | H that it matters |
| BC11 compression vs L1 | L1 scans: one-bunch BC11 BLEN peak at -26.4 (2 nC, "11 ps"), ~-27.3 (1.6 nC, "11 ps"), ~-29.5 (1.6 nC, "13 ps") | not compared | direct test of an effective L1 offset | M |
| L1 phase within a run | BC11 BLEN held constant (cv 0.01) at a per-run set point while L1 PACT moves 0.5-1.6 deg (feedback on) | one effective L1 per run (+ session offset) | the structure is right; PACT is not the beam phase; operators distrust absolute phases ("L1 around -23 ... mistrust", "absolute phase ... meaningless") | M |
| BC11 losses / collimators | E300 0-2 %; E331 6-12 %, L1-dependent (worst at -21); collimators removed ~100 pC on 4/30 and are used against a drive tail | no losses (CNF transmission ~1); S2E collimation exists only at BC20 (CN2069) | E331 drive loses ~0.1-0.25 nC at BC11 (assumed) | M |
| Laser heater | on in both sessions; acts on the witness only ("scissor the witness ... no impact on the drive") | off | witness slice energy spread missing; S2E has a heater model (addLHmodulation, timing offset) | M-H |

### 2.3 L2, BC14

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| L2 scan topology | L2_PHASE.MKB moves LI12/13/14 SBST PDES by the full scan; LI11 SBST stays 0, so K11_4..K11_8 (L2 stations on the LI11 sub-booster) do not move | FACET2-S2E sets one phase and one uniform gradient for all of K11_4..K14_* | real scan gain ~0.8 by station count plus a fixed K11 contribution at an unlogged phase; likely part of the per-run L2 gains and shifts the fits needed | H (topology), L (magnitude) |
| Offline klystrons | live model zeroes K11_3, K14_7, K15_2, K19_7, K19_8 | S2E keeps K14_7, K15_2, K19_7/8 active (uniform gradient) | energy-gain distribution and wake/phase weighting; small | M |
| Cavity phase convention | live model: SBST PDES + KLYS PDES per station; amplitude ENLD x per-linac fudge to the design energy | single phase per linac | per-station phase offsets not in the DAQ | M |
| BC14 compression peaks | two peaks: saturated plateau = drive, more negative secondary = witness; spacing grows with BC11 (2 nC: unresolved at 6000, ~2.0 deg at 9000, ~4.4 deg at 12000; 1.6 nC "13 ps": ~7-10 deg); feedback can hop between the two basins | L2 anchored on the plateau (drive) | anchor is on the right bunch (E300 BLEN check: every scan ends on the drive peak, 64-88k counts; 15668 shows the witness bump ~6 deg earlier); the peak spacing is a cheap check of s1 | H |

### 2.4 BC20, FF, spectrometer, XTCAV

| Item | Measured / logged | Model | Difference | Conf. |
|---|---|---|---|---|
| Sextupole strengths | E300 readbacks S1EL 1400 / S2EL -3200 / S3EL -1150 = centres of the operators' strength scans (S1 1000-1800, S2 -2800..-3600, S3 -750..-1550); scan ranges up to S1 400-2000, S2 -1600..-4000 | CNF box S1EL 1881-2298, S2EL -4350..-3559, S3EL -1197..-979 | operating S1/S2 outside the box in both sessions (E331 assumed ~E300); strongly reshape the DTOTR2 image (4/24 catalogue) | M |
| Sextupole movers | 4/13 up to +-0.97 mm | box +-0.75 mm | partly outside | L |
| FF optics | 5/1 06:40 design 50 cm solution; delivered beta* 1.4-2.7x design on 4/28 | design | image widths, not separation | M |
| Spectrometer quads / B5D36 | live model: Q0D <- LGPS 3141, Q2D <- 3091 (confirms the v2 swap), Q2FF <- 1910; April-26 config (B5D36 16, E 13 GeV) is not the 5/1 state | v2 mapping; Q2FF fed from 3031 (125.98 vs 125.91, negligible); B5D36 10 GeV/c | consistent | H |
| XTCAV calibration E331 | one printout value, 1035 um/deg; other refs ~1150 (4/12, 22 MV), E300 mean 1200.5; jitter method suggests E331 ~ E300 | fixed 1035 (E300 1200.5 mean) | E331 streak scale possibly 5-15 % off; scales every measured E331 separation and the target images | M |
| XTCAV +-90 asymmetry | elog: -90 reads larger on all 4 days (ratios 1.07-1.44); E331 pairs: +90 larger in 5 of 6 (0.85-1.49) | one calibration for both signs; model D-W transverse offsets only | single-sign E331 runs carry a sign- and state-dependent bias of tens of um; likely a D-W transverse offset at DTOTR2 (logged 70-100 um D-W orbit offsets) | M |

## 3. Diagnosis

The separation at the XTCAV is set by a chain: injector separation s0 -> D-W energy difference entering BC11 (L0B phase, L1 phase, gun phase, delay, bunch lengths, beam loading) -> post-BC11 separation s1 = s0 - abs(R56) dE/E -> L2 chirp acting on s1 through BC14 (the scanned LI12-14 part plus the fixed K11 part) -> BC20/FF/spectrometer -> XTCAV streak scale. Because s1 is a difference of comparable numbers, few-percent errors in s0, a few MeV in the BC11 energy difference, or a degree of effective L1 move s1 by tens of percent, which shows up as both the separation-minimum offset and the slope ratio. The probe's charge-to-the-ceiling solution is the surrogate using the only levers it has (beam loading via charge, delay, sextupoles) to fake this. The likely real causes, in order: (1) the BC11 energy difference / effective L1 / L0B balance, never checked against the measured +8..+14 MeV; (2) the E331 delay (labels used as delays; TCAV0-matched ~8.0-8.4 ps instead of 8.8); (3) the gun phase and bunch lengths; (4) the L2 scan topology (K11_4..8 fixed); (5) the E331 XTCAV calibration. Image-shape items (sextupoles, heater, FF beta*) matter for TV but not for the separation.

## 4. Plan

### Phase 0: recalibrate S2E against the elog (no surrogate; about 1-2 days)

All runs on CPU (Impact-T + Bmad) inside the usual budget (<= 64 threads). Each step compares a model number with an elog measurement for both sessions (E300 1.6 nC "13 ps"; E331 2.1 nC PSDL 126.2).

| Step | Model computation | Elog target | Sets |
|---|---|---|---|
| 0.1 Gun convention | Impact-T Schottky scan (charge vs gun phase, low particle count) for witness-only and drive-only | witness extinction at 0 with operation at +20 deg; drive extinction offsets | the model gun phase corresponding to the operators' setting |
| 0.2 Bunch lengths | Impact-T grid over laser sigma_t (per bunch if needed) and gun phase at 1.6 and 2.1 nC; fit widths at the TCAV0 location | W/D fit widths and their charge scaling | laser pulse lengths (+ gun phase) |
| 0.3 Delay | Impact-T delay scan at the recalibrated gun; TCAV0-equivalent peak-to-peak (+-90 mean) | E331 126.2: ~6.9 ps; 1.6 nC: 7.1-7.5 ps | cathode delay per session; E331 PSDL steps assumed +-1 ps (pending data) |
| 0.4 DL10 / BC11 energies | Bmad single-bunch (drive-only, witness-only) tracking to DL10 and BC11 with L0B chosen for DL10 balance | D-W at BC11 +8 (2 nC) .. +14 (1.6 nC) MeV; DL10 within 0.3 MeV | effective L1 phase and L0B per session |
| 0.5 BC11 L1 scan | one-bunch BC11 compression peak vs L1 (BLEN proxy) | -26.4 / -27.3 / -29.5 deg (state-dependent) | L1 phase offset (cross-check of 0.4) |
| 0.6 BC14 L2 scan | per-bunch BC14 peaks vs L2 with the corrected L2 topology | drive/witness peak spacing vs BC11 set point | s1 and the K11 fixed-phase share |
| 0.7 End to end | full S2E at the recalibrated settings for 2-3 E331 runs and the 3 E300 runs | measured separation vs L2 curves, minimum positions, operating-point XTCAV separations (5/1 130 um; E300 ~200 um) | go / no-go for the campaign |

S2E code changes needed before 0.6/0.7 (FACET2-S2E / twobunch-s2e-rl, local branches):
- L2 topology: K11_4..K11_8 at a fixed phase (new setting, default from Phase 0.6), LI12-14 stations carry the scan.
- Zero the offline klystrons (K11_3, K14_7, K15_2, K19_7, K19_8) with the remaining stations rescaled to the same linac energy gains.
- Laser heater on the witness (existing addLHmodulation, timing offset onto the witness; strength as a knob or a fixed per-session value).
- BC11 energy collimation option (new; S2E has collimation only at BC20) for E331.
- Q2FF <- LGPS 1910 in the E331/E300 machine configs (cosmetic).

### Phase 1: new training campaign (about 1-1.5 days at 64 workers)

Centre the boxes on the Phase 0 settings for each session and widen what the elog shows is outside today's box:

| Knob | Today (c_b3w2) | Proposed |
|---|---|---|
| d2 delay (cathode) | 7.0-11.5 ps | 6.5-11.5 ps |
| laser sigma_t | 1.147-1.193 ps (one value for both) | +-25 % around the Phase 0 value, separate witness / drive if 0.2 needs it |
| gun phase | +-0.5 deg | +-6 deg around the recalibrated phase |
| drive_fraction | 0.66-0.80 | 0.64-0.80 (centre 0.72) |
| charge | 1350-2450 pC | 1400-2300 pC (centred on the toroids) |
| L0B phase | +-0.5 deg | +-4 deg |
| L1 phase | -27.5..-16.5 | same, plus the L1 energy offset as now |
| L2 | one L2PhaseSet | scanned LI12-14 phase + K11_4..8 fixed phase (+-10 deg) |
| BC20 sextupole strengths | golden +-10 % | S1 300-2300, S2 -1500..-4400, S3 -200..-2000 |
| sextupole movers | +-0.75 mm | +-1.5 mm |
| heater (witness) | off | strength 0..nominal (or two fixed levels) |
| BC11 collimation | none | off / E331-like cut (binary or cut fraction) |

Design: nested like widebox (injector LHS x per-injector linac draws), about 400-500 injector points x 8 linac draws (about 3500-4000 Bmad rows), half of the linac draws in the recalibrated E300/E331 regions, golden pairs as before, CSR and transverse wakes on, beams saved at BL11356, BL14888, BL20_4, XTCAVF. A held-out evaluation set (~10 %) for acceptance.

### Phase 2: surrogate retrain (GPU 0, about 1 day)

- The new knobs change the conditioning vector, so retrain the CNF with the c_b3w2 recipe (latent dims, EMA, compression-weighted sampling), warm-started from c_b3w2 where the architecture allows (new input columns zero-initialised), otherwise from scratch.
- Acceptance against held-out Bmad rows in the E300/E331 regions:
  - per-bunch centroid separation at XTCAVF;
  - the D-W energy offset;
  - BC14 peak positions;
  - DTOTR2 image TV floors.
- Also compare with c_b3w2 on the old box.

### Phase 3: fitting updates

- Per-session priors from Phase 0 (delay, laser sigma_t, gun phase, drive_fraction 0.72, L0B for DL10 balance, heater, BC11 cut); per-run effective L1 as now (BLEN11 held); L2 through the new topology with the per-run shift and gain kept as nuisances; L2 anchor on the drive peak as now.
- E331 XTCAV calibration as a fitted session nuisance (prior +-10 % around 1035) unless a calibration DAQ is found; E300 keeps 1200.5.
- Sign asymmetry: a per-session drive-witness transverse offset at DTOTR2 as a nuisance, tested first on the E331 +-90 pairs.
- Keep beam_frame rendering, the model-free windows and the optional separation term (--w-sep) from Stage E; drop it if the recalibrated model already keeps the witness in view.
- Order: E300 alone (regression test against Stage D3/E numbers), E331 alone, then joint A and B.

### Phase 4: validation

Held-out window steps, the +-90 pairs, the TCAV-off run 16035, and the so far unused E331 SYAG energy spectra as an independent check of the D-W energy offset vs L2.

## 5. Data requests (from the elogs / archives)

1. A TCAV0 shot or a Schottky scan at PSDL 127.2 and 125.2 on 5/1.
2. PSWP (split waveplate) on the 4/15 evening (after the 11:15 dithers) and on 5/1.
3. BC11 collimator positions on 5/1 and 4/15.
4. Laser heater energy and timing on both days.
5. BC20 sextupole BDES (LGPS 2145, 2165, 2335, 2365, 2195, 2275) and mover positions on 5/1.
6. L0B (10-4) phase on both days.
7. K11_4..K11_8 klystron PDES / ENLD on both days. The live model server's archived LEM PVs (BMAD:SYS0:1:FACET2E:LEM:L2_FUDGE, L2_CHIRP) or the SCORE configs may have them.
8. Any E331 XTCAV calibration DAQ.

## 6. Risks and decision points

- Phase 0.7 is the gate: if the recalibrated S2E still misses the measured separation curves by more than about 20 %, the missing physics is elsewhere (wake models, CSR, microbunching, BC14 feedback actuator), and a campaign would encode the same gap. Stop and reassess there.
- The gun-phase convention (0.1) may not be mappable cleanly. Then fall back to matching TCAV0 (separation + widths) directly with sigma_t and the delay.
- The screen witness-fraction excess has no explanation yet. Do not fit it; check it in Phase 0.7.
- More knobs dilute the training density. Keep the E300/E331-region concentration and test acceptance before fitting.
