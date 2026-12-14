# Stage G plan after the 12-04 GPSR shift data (written 12-05 ~20:40)

The detailed plan for the beam-state and slice-BPM work, updated with what the 12-04 GPSR shift DAQs change (Ryan 12-05: "have a fork update the detailed plan accordingly with changes"). Day-by-day results stay in `docs/stageG_log.md` (12-05 entries 08:35 .. 20:45). Machine-to-model choices are Ryan's; they are listed as questions in §5, not decided here.

## 1. Where things stand

- **Q6E −145.0 kG adopted for both days.** LI20:LGPS:2251:BACT reads −145.00 in every DAQ from 12-03 11:03 (BEAMPHYS_20442) to 12-04 19:01 (E331_20481, the last DAQ before the slice-BPM block). The D1203/D1204 fits before 12-05 held the bundle baseline −142.27; −145 takes the S2EL_y slice-BPM pair from χ²/N 18.5 to 1.3 (surrogate and Bmad; BPM 2445 confirms).
- **BC20 unchanged 12-03 11:03 → 12-04 19:01:** every BC20 quad, boost, sextupole, and the 8 mover setpoints (S1EL 0.60 / −1.00, S2EL 0.98 / 0.20, S2ER 0.64 / −0.77, S1ER −0.50 / −0.50 mm; PVs SIOC:SYS1:ML00:AO551/556/501/506/516/521/566/571). On 12-04 four FF correctors differ from 12-03 (XCOR 3026 −0.08, 3086 +0.043, 3116 −0.047, 3276 +0.071), the same from 10:17 to 19:01. Survey: `XTCAV_analysis/daq_survey.py`, table `XTCAV_analysis/daq_survey.json`.
- **Mover readbacks** (notebook meetings/2026-11-19, Zack): the readbacks are cam angles converted by trigonometry; CAMS (potentiometer, AO+2) are more trustworthy than LVDT (AO+1); setpoints are usually within 50 µm of the readbacks (here the pots agree within 0.02 mm); "use the setpoints (totally relative, and NOT in order)". So setpoints / pots, not LVDT. FACET2-S2E `experiment.py` reads the LVDTs (AO502/507/517/522/552/557/567/572), which differ from the setpoints by up to 0.9 mm.
- **Open: is mover zero the magnet centre on the design orbit?** Ryan 12-05: "yes, I think so". Against it: Zack's "totally relative" and the ops decks' "sextupole magnetic centres not established" (claude/analyses/2026-06-11). Test running (`setpoint_queue.sh`, GPU 0, from 20:23, log `results/stageG/logs/setpoint_queue.log`): offsets prior centred on the setpoints, Q6E −145 — D1204_SPJ3 / SPJ5 (joint, ±0.3 / ±0.5 mm), D1204_SPI3 (12-04 images, ±0.3), D1203_SP3 (12-03 images, ±0.3, then held-out). Accept the setpoints if image loss and slice-BPM χ²/N stay near the free fits (D1204_QJ: img 0.668, pairs 3.75, steps 1.67, abs 4.03).
- **S2 offsets at Q6E −145 (mm):**

| | S2EL_x | S2EL_y | S2ER_x | S2ER_y |
|---|---|---|---|---|
| Mover setpoint | +0.98 | +0.20 | +0.64 | −0.77 |
| Slice-BPM pairs + steps (S2 free) | −0.35 ± 0.06 | −0.31 ± 0.09 | +0.30 ± 0.07 | −0.85 ± 0.08 |
| Slice-BPM absolute shapes only | −0.03 ± 0.12 | +0.32 ± 0.10 | −0.26 ± 0.26 | +0.75 ± 0.15 |
| Joint D1204_QJ / QJb | −0.72 / −0.69 | +0.52 / +0.22 | +0.02 / +0.02 | −0.58 / −0.61 |
| 12-04 images only (D1204_Q) | −0.87 | −0.53 | −0.34 | +1.00 |

- Images cannot tell the sign of a y offset (beam-size effects go as offset²); centroid responses (slice-BPM pairs and steps) are linear in it and pick S2ER_y ≈ −0.85. The absolute shapes pick the other basin, and they carry the unexplained part below.
- **Unexplained: the absolute vertical dispersion.** BPM 2445 dY/dX +0.10 measured against −0.017 in the model (J2, −142.27); energy-jitter η_y at 3156 / 3218 in E331_20446 is −21 / +9 .. +18 mm with a simple regression but +6.6 / −19 mm with Y2445 added as a regressor (`slicebpm-runtime/analysis/2026-12-04_block/joint_fit/daq_dispersion/README.md`), so even its sign depends on how incoming y jitter is handled. The joint fits absorb it with free extra-dispersion terms (QJ: x1 y1 x2 y2 +18.2 −6.3 −14.2 +11.5 mm).

## 2. The GPSR shift data

- **Pulled** (Ryan, 12-05 evening; .mat files only so far): every 12-03 and 12-04 DAQ, `XTCAV_analysis/<EXPT>_<RUN>/`, listings `XTCAV_analysis/daq_listing_2026120{3,4}.txt`.
- **Knobs:** M12 = SIOC:SYS1:ML00:CALCOUT054, M34 = CALCOUT055, −5 → +5 in 11 steps. They move only the spectrometer quads, downstream of the IP: M12 Q0D = Q2D −118.0 → −113.5, Q1D 191.2 → 169.9 kG; M34 Q0D = Q2D −136.7 → −99.1, Q1D 191.6 → 171.0 kG. Dipole = LI20:LGPS:3330 BACT (10.0 / 7.0 / 2.5; 10.5 in the calibration DAQs).
- **Runs (12-04):**

| Time | Dipole | Runs | DTOTR1 frames |
|---|---|---|---|
| 11:41 | 10 | 20453 test M12 (DTOTR1 + DTOTR2, same 238 shots) | ROI 70 × 1926 px |
| 12:52 | 7 | 20454 XTCAV calibration | ROI 1 × 1798 px |
| 13:01–13:55 | 7 | M12 on: 20455/56/57 (retakes after collimator moves); M34 on 20458, off 20459; M12 off 20460 | ROI 1 × 1798 px |
| 14:15–15:01 | 10 | M12 on 20463; M34 on 20464, off 20465; M12 off 20467; M34 at −90: 20468 | ROI 1 × 1798 px |
| 16:14, 17:14, 17:59 | 7, 2.5, 10 | XTCAV calibrations 20471, 20472, 20477 | full 2040 × 2040 |
| 17:20–17:43 | 2.5 | M34 on 20474 (20473 stopped after 1 step), M34 off 20475, M12 off 20476 | full |
| 18:02–18:26 | 10 | M34 on 20478, M34 off 20479, M12 off 20480 | full |
| 19:01 | 10.5 | 20481 XTCAV calibration on DTOTR2, 20 MV | — |

- **The 12:52–15:01 DTOTR1 data are probably unusable:** the saved ROI is 1 pixel wide at x = 2039 (the sensor's last column), and 20454 is 4.7 MB in all for 320 frames (the .mat alone is 3.4 MB). This matches Ryan's notes: "4pm DTOTR1 images didn't come through, problem with ROI … 5pm restarting gpsr". Assumption until the images are opened. The 16:14–18:26 runs have full frames (8.3 MB each; that is why 20474–20480 are 23 GB). There are no usable XTCAV-on M12 runs and no usable −90 run after the restart.
- **12-03:** BEAMPHYS_20442 (11:03), "2-bunch baseline slice emit": M12, 21 steps × 100 shots, XTCAV off, dipole 10, full frames, 17 GB. Same BC20 settings as the 12-03 LPS window (14:00–22:50), and three hours before it.
- **Beam state vs the evening block** (DAQ medians; the evening from the beamtime reference doc §5.5):
  - XTCAV 10 MV in every GPSR run; the evening ran at 20 MV (1090 µm/deg, recalibrated 18:55; E331_20481 at 19:01).
  - BC14 BLEN (BLEN:LI14:888:BRAW) 5.7k–6.1k; the evening goal 7.1k, 10.5k late in R10. BC11 BLEN 4.9k–5.0k.
  - L1 (KLYS:LI11:11/21 FB FAST_PACT) −22.3 to −23.1°; 20481 −23.8°; 12-03 20446 −25.5°.
  - Charge (TORO 2452) 1.33–1.37 nC to 15:01, 1.53–1.54 nC from 16:14 (12-03: 1.53).
  - Heater power (PMTR:HT10:950) 2.9–3.0 against 1.64 in 12-03 20446; PSDL motor 46.20 in every run, as on 12-03.
  - Collimators: COLL 2069 motor 7450–7699 until 15:01, 12698 from 16:14; COLL 2072 −33168 (12-03 −28151); 2085 gap 10.0 until 15:01, then 5.01 (20481 and 12-03: 6.0); 2086 5.0 → 2.5 (20481 and 12-03: 3.0).
- **DTOTR1** (Ryan): the same screen position as DTOTR2. For these runs its YAG crystal is parallel to the camera's image plane; DTOTR2's crystal is normal to the beam and viewed at an angle. We fit our own blur. Camera CMOS:LI20:3505 (Hamamatsu C13440-20CU), 2040 × 2040, RESOLUTION 3.76 µm/px, X_ORIENT negative; DTOTR2 is CAMR:LI20:107 (Mako G-125B), 1292 × 964, 31.22 µm/px. Both are the lattice's single DTOTR element, so the existing XTCAVF/MFFF → DTOTR transport applies.

## 3. What these data add, and what they cannot

- **Adds: the vertical dispersion at the IP and its slope.** The M34 scans change R33 / R34 from the IP to the screen; the two dipole settings (10, 2.5) change the screen's own dispersion 4×. A model check (Bmad centroid model, D1204_Q state, Q6E −145, no incoming dispersion; `results/stageG/doc1205/gpsr/ip_eta_basins.json`) gives η_y at the IP marker MIP of +0.3 mm with the images' offsets (S2EL_y −0.53, S2ER_y +1.00), −18.9 with S2ER_y −0.85, −23.9 at the setpoints, and −24.5 at D1204_QJ. η'_y is −1.2, +4.5, −1.3 and −4.4 mrad. So the two S2ER_y basins differ by ~20 mm of IP η_y, and a measurement to ±5 mm decides between them. **Correction 12-06 06:20 (log 12-06 06:20):** those cases kept D1204_Q's S1 offsets (S1ER_y +1.33 mm); with each fitted state's own 8 offsets the S2ER_y < 0 states give IP η_y −3 .. −5 mm and the S2ER_y > 0 image fits −1 .. +2.4 mm (at BPM 3156: −1.7 .. −3.4 against +3.8 .. +12.2), and the measured −3.5 at the IP / −4.7 at 3156 sides with S2ER_y < 0 (`results/stageG/doc1205/offsets/eta_states.py`).
- **Adds: y–z tilt and energy-slice centroids** with XTCAV on (20474, 20478), and the horizontal analogues from M12 (20476, 20480, 12-03 20442) for the S2EL_x / S2ER_x and energy-orbit question.
- **Adds: an independent instrument.** Camera centroids do not share the BPMs' gain, roll or incoming-jitter regression problems; DTOTR1's 3.76 µm/px against DTOTR2's 31 µm/px.
- **Adds: XTCAV-off rows in December.** The daq_dispersion README found none, so η_x at 3156/3218 was contaminated by the XTCAV toggling; 20459, 20460, 20465, 20467, 20475, 20476, 20479 and 20480 are XTCAV-off BSA data.
- **Cannot, without the model:** separate the screen blur from the beam size at the waist (both add in quadrature in a quad scan), so emittance and β from a model-free fit need the blur fixed elsewhere. Centroids are blur-free, so dispersion and tilt are not affected.
- **Cannot, directly:** the evening's longitudinal state. BC14, the XTCAV amplitude, the charge (before 16:14) and the collimators differ, so the GPSR runs need their own L1 / L2 offsets in any model fit.

## 4. Staged plan

**Stage 0 — BPM jitter dispersion in the 12-04 DAQs (CPU, ~1 h, no images).** Run `daq_dispersion.py` (within-step fits) on 20453–20481: η_x, η_y at 2445, 3156, 3218, 3265 and 3315 from the energy jitter (δ from X2445), XTCAV-off rows separately, with and without Y2445 as a regressor. Why: first clean December η_x at the IP BPMs; it checks whether the 12-03 η_y (−21 / +9..+18 mm) and its regression dependence hold with the same magnets. Output: a table added to the daq_dispersion README. Decision: none; it is the reference for Stage 1.

**Stage 1 — screen centroids, model-light (~1 day after the pull).**
1. Pull the full-frame runs (Q3) and open 20454 to confirm the 1-pixel ROI.
2. Per shot: background-subtracted DTOTR1 frame, cropped and binned, then centroid x, y and per-energy-slice / per-time-slice centroids. Orientation from X_ORIENT, scale 3.76 µm/px pending Q4.
3. Per step: regress the screen centroid on δ (X2445). The slope is the total screen dispersion D(k) = D_dip + R33(k) η_IP + R34(k) η'_IP, and the same for x. R-matrices IP → DTOTR come from Bmad with each step's Q0D/Q1D/Q2D BACT and the dipole BACT. Fit η_y, η'_y at the IP from 11 steps × 2 dipole settings (XTCAV off: 20475, 20479); η_x, η'_x from 20476, 20480, 20442.
4. With XTCAV on (20474, 20478): per time slice, centroid y(k, dipole) = D(k, dipole) δ_s + R33 y_s + R34 y'_s, giving the slice energy δ_s, y_s and y'_s at the IP. That yields the intra-bunch vertical dispersion and the y–z tilt. Time axis from 20472 / 20477.
5. Compare with the model's IP η_y for each offset solution (§3), with the slice-BPM absolute shapes, and with Stage 0.

Decision: if η_y,IP is measured to about ±5 mm, it separates the S2ER_y basins (≈0 against ≈ −20 mm), and Stage 2a follows. If the measured value matches neither, the absolute vertical dispersion has a source outside the sextupole offsets (incoming η_y, a BPM or screen calibration error); that becomes the next question for Ryan before any fit uses it.

**Stage 2 — into the fit (choose after Stage 1).**
- **2a. η_y,IP / η'_y,IP (or D(k)) as a constraint in the joint fit** (~0.5 day): a χ² term beside the slice-BPM one in `joint_fit.py`, with the model's response from the Bmad centroid model or the joint_lin expansion. Cheapest, and blur-free.
- **2b. DTOTR1 images as their own session in the state fit** (~2–4 days): a new session with its own L1 / L2 offsets per run, XTCAV 10 MV with the streak from 20472 / 20477, the dipole per run, Q0D / Q1D / Q2D per step from the DAQ, its own blur (the existing `fit_blur` / `blur_u` machinery, separate for DTOTR1), its own pixel scale, charge 1.54 nC, heater and collimators as recorded. Needs: the Cheetah MFFF → DTOTR segment with per-row spectrometer quads and dipole (check it supports that), a DTOTR1 loader for 2040² frames, and a validation of that segment against Bmad at the scan settings. In the fit the blur can be separated from the beam size against the model's emittance.
- **2c. 20453 cross-calibration** (~0.5 day, once its images are pulled): DTOTR1 and DTOTR2 on the same 238 shots, if both cameras saw beam. Gives DTOTR1 scale, orientation and blur relative to DTOTR2, whose blur the D1203/D1204 fits already fit. DTOTR1's ROI there is a 70-px strip, so mainly the energy (y) profile.
- **12-03 20442** goes into Stage 1 step 3 (η_x, η'_x at the IP on 12-03, the same BC20 settings) and, if 2b is built, a 12-03 DTOTR1 session next to D1203.

**Stage 3 — full 6D GPSR** (`/home/rwu4/photoinjector-rl/gpsr`, roussel-ryan/gpsr v0.2.0; GPU-days) only if no one else is reconstructing these runs (Q1). A reconstruction by the people who took the data would replace most of 2b, as a target to compare our model's beam against.

## 5. Questions for Ryan

1. Is someone already reconstructing these runs with GPSR? If so, can we get their 6D result and their DTOTR1 calibration (scale, energy axis per dipole setting)?
2. Keeper runs: are the 12:52–15:01 DTOTR1 images lost to the ROI problem (1-px ROI in every run's metadata), leaving 20471–20480 plus 20442? Among the 13:01–13:31 retakes after collimator moves, which counts, if any images survive?
3. Pull approval (replaces the earlier command, which included the 1-px runs; ~135 GB, mostly full-frame DTOTR1; 20454 is 4.7 MB, to confirm the ROI):
   `CAMS="DTOTR1 DTOTR2" bash /home/rwu4/photoinjector-rl/XTCAV_analysis/fetch_daq_day.sh 20261203 20261204 20442 20453 20454 20471 20472 20474 20475 20476 20477 20478 20479 20480`
4. DTOTR1 calibration: is 3.76 µm/px (RESOLUTION) the scale in the beam's frame? At what angle is the crystal to the beam, and along which axis does the footprint stretch by 1/cos?
5. Machine-to-model: may the GPSR runs be fitted as a separate session with the evening's transverse settings (the DAQs show identical BC20 magnets, movers and FF correctors from 10:17 to 19:01) but their own L1 / L2 offsets, charge, heater and collimators?
6. The energy axis on DTOTR1 at dipole 7 and 2.5: the dipole calibration 20452 used DTOTR2 only. Model dispersion, or a calibration from the GPSR team?

## References

- `docs/stageG_log.md` 12-05 08:35, 10:45, 11:30, 20:30, 20:45.
- `XTCAV_analysis/daq_survey.py`, `daq_survey.json`, `daq_listing_2026120{3,4}.txt`, `fetch_daq_day.sh`; `to_srv01/from_srv20_daq.sh` (list mode).
- `slicebpm-runtime/analysis/2026-12-04_block/joint_fit/daq_dispersion/README.md` (energy-jitter dispersion, mover PVs).
- Notebook: meetings/2026-11-06_beamtime (Auralee's mover PV list), meetings/2026-11-19_slac_many_meetings (Zack), meetings/2026-12-3_mbrl_beamtime (ROI problem, GPSR timing), claude/analyses/2026-06-11_e300-ops-decks-analysis, claude/analyses/2026-12-05_beamtime-1203-04-reference §5.5.
- Model check: `results/stageG/doc1205/gpsr/ip_eta_basins.py` and `.json` (needs the scratchpad `s2ely/tao_model.py`; run with the bmad-qpad-dev Python).
