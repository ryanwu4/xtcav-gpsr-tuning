"""Stage E: one state fit over several sessions: E300 (2026-04-15) and E331 (2026-05-01).

Each session gets its own ForwardModel (its own spectrometer optics in the Cheetah segment, TCAV
voltage from its own calibration, vertical image scale, and per-run L1 / L2 reference / L2 scan
gain); the models share parameter TENSORS according to the variant (Ryan, 2026-11-02):

  A  one machine state: all 31 machine knobs shared, except per session the cathode charge and
     the laser-delay offset (attach_session_knobs; Stage F: the two pulse lengths as well; further
     inputs with --session-knobs); image blur and the FF quad trims shared
  B  separate machine states: every machine knob per session; only the image blur shared
     (the "model-error" term)

Session inputs:
  E300  the three Stage D3 runs, windows from results/stageD3/step_selection.json, image-cut targets
        (targets_rowref_clean_streak0.6), TCAV at the dedicated 04-15 calibration (1219/1182 um/deg).
  E331  the 12 streaked runs, windows and L2 references from results/stageE/step_selection.json,
        targets from results/stageE/<run>/, TCAV fixed to the logbook calibration (14.19 um/um) on the
        E331 06:40 spectrometer optics; per-run laser separation (logbook) and the injected charge
        in the base row; 16035 (TCAV off) adds TCAV-off targets on its window.

Single-session runs (--sessions E300) reproduce run_stageD3_fit J_win restart by restart (the
check that this loop is the D3 loss).

  CUDA_VISIBLE_DEVICES=0 XTCAV_ROWFIT_WORKERS=12 OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src \\
    ~/miniconda3/envs/slac-rl/bin/python scripts/run_stageE_fit.py --sessions E300 E331 --variant A
-> results/stageE/fits/<tag>.json (+ render/<tag>.npz)
"""

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageD3_fit as D3  # noqa: E402
from run_stageD2_reach import ALL31, CAL_DEDICATED, VEFF_DEDICATED, get_setup, subset_setup  # noqa: E402
from run_stageD_fit import orient_targets  # noqa: E402
from xtcav_gpsr_tuning.fit import (ForwardModel, _nuisance_prior, calibrate_veff,  # noqa: E402
                                   charges_from_pulses, eval_loss_chunked)
from xtcav_gpsr_tuning.segment import set_quads_kG  # noqa: E402
from xtcav_gpsr_tuning.stage_d import _u, conditioning, load_targets, provenance  # noqa: E402

REPO = D3.REPO
OUT = REPO / "results" / "stageE"
MC = D3.MC
CHARGE_KEY, DELAY_KEY = "distgen:total_charge:value", "distgen:t_dist:dists:d2:avg_t:value"
# Stage F bundles (39 knobs): separate witness / drive laser pulse lengths replace sigma_t_ps (fitted per session,
# Ryan 11-04: prior N(centre, 0.3 ps); E331 at the TCAV0-matched lengths, E300 at golden, no E300 pulse data);
# Q6EkG held at the bundle baseline (the same fitted DOFs as the 37-knob fits otherwise).
SIGT_W, SIGT_D = "distgen:t_dist:dists:d1:sigma_t:value", "distgen:t_dist:dists:d2:sigma_t:value"
SIGT_CENTRE_PS = {"E300": (1.17, 1.17), "E331": (1.86, 2.24)}
SIGT_SIGMA_PS = 0.3
SESSION_KNOBS_A = (CHARGE_KEY, DELAY_KEY, SIGT_W, SIGT_D)
SESSION_KNOBS_EXTRA = []          # --session-knobs KEY ...: further inputs a variant A fit keeps per session (11-23: drive
#                                   fraction and solenoid; session_priors.session_knobs)
E331_CAL_SCALED = 14.19           # logbook 05-01 07:52 (1035 um/deg)
E331_CHARGE_PC = 2150.0           # injector toroids (1.31x E300's 1.63 nC)
SPECTROMETER = ("Q0DkG", "Q1DkG", "Q2DkG")
# Stage G (docs/stageG_log.md, Ryan 11-05): per-session S20 settings for MFFF-plane bundles (ForwardModel.mfff).
# "cnf": surrogate inputs (base-row value, prior sigma); "ff": the MFFF -> XTCAVF segment settings (value, sigma).
# E300 = the 04-15 TEST_15668 supply readbacks (facet2-twobunch-rl-deploy pvs.MAGNETS_IN_DAQ), sigma 1 % (correctors
# 0.01 kG.m). E331 has no S20 readbacks: the FF quads from the 05-01 06:40 printout (sigma 3 %), the rest at the 04-15
# readbacks, wide: S1EL / S2EL 300 kG, correctors 0.05 kG.m, launch quads 10 % (Ryan 11-05); S3EL 10 %, L/R
# differences 150 kG (assumptions Ryan kept).
_S20_0415 = {"S1ELkG": 1400.0248, "S2ELkG": -3199.927, "S3ELkG": -1150.0273,
             "S1ER_dkG": 1399.9952 - 1400.0248, "S2ER_dkG": -3196.3857 + 3199.927, "S3ER_dkG": -1149.9828 + 1150.0273,
             "Q19851kG": -63.763686, "Q19871kG": 42.499735}
_FF_0415 = {"Q5FFkG": -72.1891, "Q4FFkG": -81.2477, "Q3FFkG": 99.2317,
            "XC1FFkG": 0.072774, "YC1FFkG": 0.0849, "YC2FFkG": -0.039703, "XC3FFkG": 0.021586}
_FF_E331_0640 = {**_FF_0415, "Q5FFkG": -72.19, "Q4FFkG": -81.25, "Q3FFkG": 99.23}
S20 = {
    "E300": {"cnf": {k: (v, s) for (k, v), s in zip(_S20_0415.items(), (14.0, 32.0, 11.5, 14.0, 32.0, 11.5, 0.64, 0.42))},
             "ff": {k: (v, s) for (k, v), s in zip(_FF_0415.items(), (0.72, 0.81, 0.99, 0.01, 0.01, 0.01, 0.01))}},
    "E331": {"cnf": {k: (v, s) for (k, v), s in zip(_S20_0415.items(), (300.0, 300.0, 115.0, 150.0, 150.0, 150.0, 6.4, 4.25))},
             "ff": {k: (v, s) for (k, v), s in zip(_FF_E331_0640.items(), (2.17, 2.44, 2.98, 0.05, 0.05, 0.05, 0.05))}},
}
FF_CORRECTORS = ("XC1FFkG", "YC1FFkG", "YC2FFkG", "XC3FFkG")
MFFF_NEW = ("S1ER_dkG", "S2ER_dkG", "S3ER_dkG", "Q19851kG", "Q19871kG")
# Energy-feedback frame (35-input bundles, 11-17): the linac energy-gain offsets are gone (the feedback holds the beam at
# the design energies); the feedback's setpoint offsets at BC14 / BC20 take the place of L2EnergyOffset / L3EnergyOffset,
# as inputs. Widths (Ryan 11-18): 0.1 % of the setpoint each = 4.5 / 10 MeV. They are errors of the feedback's targets,
# not RF amplitude errors: the BC14 dispersive BPM (LI14 801) holds its per-run medians within 0.08 %; BC20 has no BPM
# in the DAQ and takes the same relative width. The first two new-frame fits (E331_H_long_vb10 / _sub05, 11-17) used
# the old L2 / L3 energy-offset widths (EFB_SIGMA_1117; configure_from_fit restores them for fit JSONs without the key).
EFB_SIGMA = {"BC14EnergyOffset": 4.5e6, "BC20EnergyOffset": 10.0e6}
EFB_SIGMA_1117 = {"BC14EnergyOffset": 8.0e6, "BC20EnergyOffset": 11.0e6}


def is_mfff(norm):
    return norm.get("treaty_point") == "MFFF"
N_PARTICLES, CHUNK, SUBSET, SUBSET_TAIL = 16384, 12, None, 0.25
RUN_GAIN = True                   # L2 scan gain per run (Ryan, 11-02); --shared-gain = D3's one gain
BEAM_FRAME = False                # --beam-frame: render window centred on the beam (ForwardModel.beam_frame, 11-03)
ROW_CORRECTION = True             # --no-row-correction: no row correction on any side (measured targets variant 'none', the
                                  # model's row correction off on every row), so the bend of x over energy stays in the
                                  # images and in the TCAV-off channel (Ryan 11-25, test on E300)
CHARGE_MODEL = "input"            # --charge-model: "input" the drive's charge share is the drive-fraction input (all fits to
                                  # 11-23); "pulses" the simulation's split, from pulse heights and lengths (Ryan 11-24)
L1_SESSION_SIGMA = {"E331": 5.0}
# Stage F 3(b) (Ryan 11-04): per-session offsets with a prior mean. L2: E331 drive compresses ~6 deg early vs the
# model relative to the D-W crossing (free-anchor test, matches the beam-based phase with K11 on crest); L1: the
# BC14 W-D spacing wants ~-1.5 deg (absolute klystron phases drift between sessions). veff: E331 XTCAV cal fitted.
L1_SESSION_MU = {}                # --l1-session SESSION MU SIGMA (default: E331 N(0, 5) as before)
L2_SESSION = {}                   # --l2-session SESSION MU SIGMA
VEFF_SIGMA = {}                   # --veff-sigma SESSION SIGMA (fractional TCAV voltage = streak calibration)
VEFF_BOUND = {}                   # --veff-bound SESSION B: hard |fraction| <= B (Ryan 11-04, after the -40 % pull)
GAIN_SIGMA = {}                   # --gain-sigma SESSION SIGMA: scan gain prior N(1, SIGMA) (ForwardModel default 0.25)
GAIN_CENTRE = {}                  # --gain-centre SESSION C (Ryan 11-19): centre of the scan-gain prior, model L2 degrees per
#                                   scan degree. Zack 11-19: 27 klystrons in L2, 5 not scanned, 27 cos(theta1) = 5 + 22
#                                   cos(theta2), i.e. 0.88-0.89 between -60 and -40 deg (docs/stageG_log.md 11-19 18:13).
Q6E_KG = {"E300": -145.0}         # Ryan 11-19: Q6E at the 04-15 readback of LI20:LGPS:2251 (= Q6E by the lattice's device
#                                   names; elog 04-13 "Q6E = -145 kG"). No 05-01 value: E331 stays at the bundle baseline.
HARD_SIGMA = {}                   # --hard-sigma SESSION N (Ryan 11-18): hard limits at N prior sigma on the scan gains, the
#                                   L1 / L2 session offsets and the energy-feedback setpoints. Every Gaussian prior is
#                                   weighted by lambda_reach (1e-4), so without a limit these widths barely bind.
HARD_SIGMA_INPUTS = {}            # --hard-sigma-inputs SESSION N (Ryan 11-18): the same kind of limit on every fitted machine
#                                   input (the surrogate's inputs and all FF settings), which --hard-sigma leaves
#                                   limited by the surrogate's box only.
E331_DELAY = {}                   # --e331-delay-tcav0 SIGMA (11-18): E331 cathode delays matched to the injector TCAV instead of
#                                   the logbook "separation" labels, prior width SIGMA [ps] (for every session of the fit).
#                                   The labels (8.8 / 7.9 / 10.3 ps) are Schottky extinction phases, not delays
#                                   (docs/stageF_proposal.md): with the matched pulse lengths the 8.8 ps beam leaves the
#                                   injector 7.3 ps apart, TCAV0 measured 6.6-6.7 ps; the exact solve gives 8.16 ps for
#                                   PSDL 126.2. The other two settings (127.2, 125.2) follow at 1 ps per PSDL unit
#                                   (Zack 11-19, Ryan's decision; 0.75 ps per unit, i.e. 7.41 / 8.91, until then). A fit
#                                   file keeps its own centres (session_priors.e331_delay), which rebuild it.
E331_DELAY_TCAV0 = {8.8: 8.16, 7.9: 7.16, 10.3: 9.16}
FF_CORR_ZERO = {}                 # --ff-correctors-zero SESSION SIGMA (11-18): the session's four FF correctors centred on 0
#                                   with prior width SIGMA [kG.m] instead of the supply readbacks. A corrector's
#                                   readback steers the machine's beam through unmodelled misalignments; in the ideal
#                                   lattice the same kick steers a centred beam off axis: YC1FF / YC2FF at the 04-15
#                                   readbacks take the dispersion at DTOTR from 59 mm to 92 mm (measured energy
#                                   profiles agree with ~56 mm). With --hard-sigma they are limited like the setpoints.
FREEZE_RUN_L2 = set()             # --freeze-run-l2 SESSION: per-run L2 shifts fixed at 0, scan gains at 1 (Ryan 11-05)
FREEZE_KNOBS = set()              # --freeze-knobs K ...: held at the session base row (inputs a bundle never saw vary)
# E331 treatment after the 11-03 audit (Ryan 11-03; docs/stageE_log.md 15:50):
#  - row correction only where the real side has a step-matched TCAV-off reference: the runs at 16035's
#    L1 / PSDL setpoint and 16035 itself (targets variant 'matched'); all other runs neither side ('none');
#  - L2 scan gain pivots at each run's BC14 centre, so a gain no longer moves the BC14 anchor;
#  - energy-axis scale nu_y: own, looser prior (the B5D36 setting is not logged for E331).
E331_ROWREF_MATCHED = ("16021", "16022", "16035")
NU_Y_SIGMA = {"E331": 0.10}
# Drive-witness separation term (Ryan 11-03, after the E331_v2 "witness out of view" result): per streaked
# E331 row, ((s_model - s_meas) / (SEP_REL * s_meas + SEP_ABS_UM))^2 times W_SEP (--w-sep; 0 = off).
# s = the energy-gated separation (fit.energy_gated_separation; measured: per-step mean of eg_sep_mean_um,
# features_rowref2.npz, the targets' row convention). E300: no separation targets.
W_SEP, SEP_REL, SEP_ABS_UM = 0.0, 0.10, 10.0
SEP_FEATURES = "/home/rwu4/photoinjector-rl/XTCAV_analysis/sim2real/results/tier0_real_features/{}/features_rowref2.npz"
# Target orientation per session (flip rows, swap signs). E300 = the D2 winner. E331: the streak direction at a
# given TCAV phase label is REVERSED vs E300 (shot-jitter centroid slope at +90 deg: E300 -1016..-1098 um/deg,
# E331 +925..+1147) while both model segments streak the same way (signed R15 +14.7 / +12.4), so the E331
# camera signs map to the model slots without the swap (scripts/stageE_pairing_check.py, 11-03).
HYP = {"E300": D3.HYP, "E331": (D3.HYP[0], not D3.HYP[1])}
SMOKE = False                     # --smoke: only steps inside the current model's L2 box, few iterations  # Ryan 11-02: one E331 L1 offset (wide prior) + the per-run 2 deg shifts


# E300 in the E331 convention (Ryan 11-22: E300 takes the E331 defaults where its set-up changes). --e300-bc14-peg puts
# each run's BC14 bunch-length peak (per-step medians of BLEN LI14 888 at >= 0.97 of the run's maximum, the definition of
# stageE_windows.bc14_centre) at l2_anchor_deg, pivots the scan gain there, and takes L1 from the klystron phase
# readbacks (run median of KLYS:LI11:{11,21}:FB:FAST_PACT, E331's source) instead of the D3 values (L2 references from
# the old-frame fits; L1 -23.70 / -26.0 / -20.0, two of them the logbook's). From the three DAQ files, 11-22
# (docs/stageG_log.md). The dict is stored with the fit (session_priors.e300_peg), which rebuilds it.
SIGMA_OVERRIDE = {}               # --sigma SESSION KEY VALUE: a session's prior width of a surrogate input (E300 11-22: delay 1 ps,
#                                   drive fraction 0.05)
BOX_BOUNDS = set()                # --box-bounds SESSION: every fitted input's range ends at the surrogate's box as seen from the
#                                   session's own base row (the default ranges are measured from the bundle baseline, which
#                                   only matters when a base value sits within the limits' reach of the box: E300's drive
#                                   fraction 0.65 and solenoid readback)
BASE_OVERRIDE = {}                # --base SESSION KEY VALUE: a session's base-row value (= prior centre) of a surrogate input, set
#                                   after everything else (E300 11-22: charge, solenoid, ... at its own DAQ readbacks)
E300_PEG = {}
E300_PEG_VALUES = {"l2_anchor_deg": -33.0, "bc14_centre_scan": {"15668": 7.125, "15671": 6.75, "15673": 6.75},
                   "l1_readback_deg": {"15668": -23.77, "15671": -25.97, "15673": -20.20}}


# ----------------------------------------------------------------------------- run registry
def e300_runs(targets_tag="_streak0.6", windows="step_selection.json"):
    sel = json.loads((D3.OUT / windows).read_text())          # --e300-windows (results/stageD3/)
    runs = []
    for r in D3.ORDER:
        spec = D3.RUNS[r]
        runs.append({"run": r, "dataset": spec["dataset"], "l2_ref": spec["l2_ref"],
                     "targets": spec["targets"].replace(".npz", f"{targets_tag}.npz"),
                     "window": sel[spec["dataset"]]["kept_steps"], "heldout": [], "separation_ps": None,
                     "off_only": False})
        if not ROW_CORRECTION:
            runs[-1].update({"targets": runs[-1]["targets"].replace("rowref_clean", "rowref_none"), "row_center": False})
        if E300_PEG:
            c = float(E300_PEG["bc14_centre_scan"][r])
            runs[-1].update({"l2_ref": float(E300_PEG["l2_anchor_deg"]) - c, "pivot_scan_deg": c,
                             "l1_anchor_deg": float(E300_PEG["l1_readback_deg"][r])})
    return runs


E331_TARGETS_DIR = None           # --e331-targets DIR: known-answer targets <DIR>/<run>.npz (stageG_truth_targets.py);
                                  # runs without a file there (the TCAV-off run 16035) are left out
SUBSPACE = None                   # --subspace FILE WEIGHT: penalty on the input pulls outside the file's directions
LAMBDA_REACH = None               # --lambda-reach: override the config's knob-prior weight (1e-4)
MODEL2 = None                     # --model2: two-surrogate fit (Stage G, Ryan 11-08): the session also goes through a
                                  # second surrogate that shares every fitted parameter; the image loss is the mean of both
# --l1-episodes SESSION (Stage G, Ryan 11-09): one L1 per BC11-BLEN episode = logbook setting + residual + drift since
# the session start, evaluated at the episode's lock (ForwardModel.attach_l1_episodes), instead of per-run shifts.
# Episode table from scripts/stageG_e331_l1_episodes.py. Priors (--l1-episode-priors): residual 0.3 deg (setting
# error), drift free (Ryan 11-10; DRIFT_SIGMA 0 = no prior; the 11-09 default was +0.2 +- 0.15 deg/h from E5's BLEN
# +0.28 and its BC11 charge +0.14 deg/h, and the first fit found -0.58).
L1_EPISODES = {}                  # session -> {"file", "resid_sigma_deg", "drift_mu_deg_h", "drift_sigma_deg_h"}
L1_EPISODE_FILE = {"E331": "results/stageG/identifiability/e331_l1_episodes.json"}
L1_EPISODE_PRIORS = (0.3, 0.0, 0.0)


def l1_episode_arrays(spec, runs):
    """Per-run (episode index, nominal - anchor [deg], lock time [h since the session's first run]) for the runs."""
    table = {r["run"]: r for r in json.loads((REPO / spec["file"]).read_text())}
    t0 = min(r["clock_h"] for r in table.values())
    lock = {}
    for r in table.values():
        lock[r["episode"]] = min(lock.get(r["episode"], 1e9), r["clock_h"] - t0)
    eps = sorted({table[r["run"]]["episode"] for r in runs})
    ep, base, t = [], [], []
    for r in runs:
        e = table[r["run"]]
        anchor = float(json.loads(Path(MC.format(r["dataset"])).read_text())["L1_anchor_deg"])
        ep.append(eps.index(e["episode"])), base.append(float(e["nominal"]) - anchor), t.append(lock[e["episode"]])
    return ep, base, t, [f"E{e}" for e in eps]


def _e331_targets(run):
    rc = run in E331_ROWREF_MATCHED and ROW_CORRECTION
    v = "matched" if rc else "none"
    if E331_TARGETS_DIR:
        return f"{E331_TARGETS_DIR}/{run}.npz", rc
    return f"results/stageE/{run}/targets_rowref_{v}_streak0.6.npz", rc


def e331_runs():
    sel = json.loads((OUT / "step_selection.json").read_text())
    runs = []
    for ds, r in sel.items():
        mc = json.loads(Path(MC.format(ds)).read_text())
        tg, rc = _e331_targets(ds[5:])
        if E331_TARGETS_DIR and not (REPO / tg).exists():
            continue
        runs.append({"run": ds[5:], "dataset": ds, "l2_ref": r["l2ref_real_deg"], "targets": tg, "row_center": rc,
                     "pivot_scan_deg": r["bc14_centre_scan"],
                     "window": r["kept_steps"], "heldout": r.get("heldout_steps", []),
                     "separation_ps": mc["laser_separation_ps"], "off_only": False})
    off = json.loads((OUT / "off_run_window.json").read_text()) if (OUT / "off_run_window.json").exists() else None
    if off and not (E331_TARGETS_DIR and not (REPO / _e331_targets("16035")[0]).exists()):
        mc = json.loads(Path(MC.format("E331_16035")).read_text())
        tg, rc = _e331_targets("16035")
        runs.append({"run": "16035", "dataset": "E331_16035", "l2_ref": off["l2_ref"], "targets": tg, "row_center": rc,
                     "pivot_scan_deg": off["bc14_centre_scan"],
                     "window": off["kept_steps"], "heldout": off.get("heldout_steps", []),
                     "separation_ps": mc["laser_separation_ps"], "off_only": True})
    return runs


SESSIONS = {"E300": e300_runs, "E331": e331_runs}


# ----------------------------------------------------------------------------- building
def session_setup(setup, session):
    """The session's FitSetup: E300 = as built (15673 value_match optics); E331 = a copy whose segment
    carries the 06:40 spectrometer quads (the FF quads read the same)."""
    if session == "E300":
        return setup
    mc = json.loads(Path(MC.format("E331_16021")).read_text())
    seg = copy.deepcopy(setup.segment)
    vm = {k[:-2]: mc["quad_mappings"]["value_match"][k]["kG"] for k in SPECTROMETER}
    # Q0D <- LGPS 3141, Q2D <- 3091: value_match has these two supplies swapped (degenerate in E300, both
    # -115.82); at E331 06:40 only the swapped assignment images IPWS1 (logbook R12 = R34 = 0) and gives the
    # measured TCAV-off image height (11-03 audit, docs/stageE_log.md 15:50)
    quads = {"Q0D": vm["Q2D"], "Q1D": vm["Q1D"], "Q2D": vm["Q0D"]}
    set_quads_kG(seg, quads, float(setup.spec["meta"]["ref_energy_eV"]))
    return dataclasses.replace(setup, segment=seg, k1_pristine=None)


def session_voltage(cfg, setup_s, session):
    if session == "E300":
        return cfg["voltage_V"] * VEFF_DEDICATED      # the D3 value: dedicated 04-15 calibration
    return calibrate_veff(setup_s, E331_CAL_SCALED)


def build(session, runs, setup_s, cfg, mode, device):
    """Concatenated base rows, run index, scan offsets and oriented targets of one session."""
    bases, ridx, scans, tg, meta, rc = [], [], [], [], [], []
    for j, r in enumerate(runs):
        mc = json.loads(Path(MC.format(r["dataset"])).read_text())
        cfg_r = {**cfg, "machine_config": MC.format(r["dataset"]),
                 "l1_anchor_deg": float(r.get("l1_anchor_deg", mc["L1_anchor_deg"])), "l2_ref_deg": r["l2_ref"]}
        base = conditioning(setup_s, cfg_r) if not SMOKE else _cond_subset(setup_s, cfg_r, mc, r)
        keys = setup_s.norm["knob_keys"]
        if session == "E331":
            base[:, keys.index(CHARGE_KEY)] = _u(setup_s.norm, CHARGE_KEY, E331_CHARGE_PC)
            delay = E331_DELAY["centres_ps"][str(r["separation_ps"])] if E331_DELAY else r["separation_ps"]
            base[:, keys.index(DELAY_KEY)] = _u(setup_s.norm, DELAY_KEY, delay)
        if SIGT_W in keys:
            for k, v in zip((SIGT_W, SIGT_D), SIGT_CENTRE_PS[session]):
                base[:, keys.index(k)] = _u(setup_s.norm, k, v)
        if session in Q6E_KG and "Q6EkG" in keys:
            base[:, keys.index("Q6EkG")] = _u(setup_s.norm, "Q6EkG", Q6E_KG[session])
        if is_mfff(setup_s.norm):        # Stage G: the session's S20 surrogate inputs (readbacks / 04-15)
            for k, (v, _) in S20[session]["cnf"].items():
                base[:, keys.index(k)] = _u(setup_s.norm, k, v)
        for k, v in BASE_OVERRIDE.get(session, {}).items():
            base[:, keys.index(k)] = _u(setup_s.norm, k, v)
        steps = list(range(base.shape[0])) if mode == "full" else r["window"]
        if SMOKE:                 # code-path check before the widened surrogate exists
            j2 = setup_s.norm["knob_keys"].index("L2PhaseSet")
            lo, hi = float(setup_s.norm["knob_low"][j2]) + 0.5, float(setup_s.norm["knob_high"][j2]) - 0.5
            steps = [i for i in steps if lo <= r["l2_ref"] + mc["L2_scan_vals_deg"][i] <= hi][:6]
            if not steps:
                continue
        raw = load_targets({**cfg, "targets_npz": r["targets"]}, device=device)
        t = {**orient_targets(raw, *HYP[session]), "off_floors": raw["off_floors"]}
        if r["off_only"]:
            t["floors"] = torch.full_like(t["floors"], float("nan"))      # no streaked targets
        bases.append(base[steps])
        ridx += [j] * len(steps)
        # gain pivot: L2 = ref + scan + shift + (g - 1) * (scan - pivot); pivot 0 (E300, D3) or the BC14 centre
        scans.append(torch.tensor(mc["L2_scan_vals_deg"], dtype=torch.float64)[steps] - r.get("pivot_scan_deg", 0.0))
        rc += [r.get("row_center", True)] * len(steps)
        tg.append({k: (v[:, steps] if v.dim() >= 2 and k in ("images", "splits", "floors") else
                       v[steps] if k in ("off", "off_floors") else v) for k, v in t.items()})
        tg[-1]["sep"] = _sep_targets(session, r, mc, tg[-1]["images"], steps, device)
        meta += [{"session": session, "run": r["run"], "step": int(s),
                  "scan_deg": float(mc["L2_scan_vals_deg"][s])} for s in steps]
    tgt = {"images": torch.cat([t["images"] for t in tg], 1), "splits": torch.cat([t["splits"] for t in tg], 1),
           "floors": torch.cat([t["floors"] for t in tg], 1), "off": torch.cat([t["off"] for t in tg], 0),
           "mask": tg[0]["mask"], "off_floors": torch.cat([t["off_floors"] for t in tg], 0),
           "sep": torch.cat([t["sep"] for t in tg], 1)}
    return torch.cat(bases, 0), torch.tensor(ridx), torch.cat(scans), tgt, meta, torch.tensor(rc)


def _sep_targets(session, r, mc, images, steps, device):
    """(2, steps) measured separation [bunch um] in the slot that has a streaked target; NaN elsewhere
    (E300, 16035, steps without a valid energy split)."""
    out = torch.full((2, len(steps)), float("nan"), dtype=torch.float64, device=device)
    if session != "E331" or r["off_only"]:
        return out
    F = np.load(SEP_FEATURES.format(r["dataset"]))
    sgn = {"+90": 1.0, "-90": -1.0}[mc["xtcav_sign"]]
    for k, s in enumerate(steps):
        v = F["eg_sep_mean_um"][(F["step"] == s + 1) & (F["streak_sign"] == sgn)]
        v = v[np.isfinite(v)]
        if len(v):
            for slot in (0, 1):
                if float(images[slot, k].sum()) > 0:
                    out[slot, k] = float(v.mean())
    return out


def _cond_subset(setup_s, cfg_r, mc, r):
    """conditioning() with out-of-box rows' L2 clipped into the box (smoke runs only: those rows are
    then dropped by the step filter)."""
    j2 = setup_s.norm["knob_keys"].index("L2PhaseSet")
    lo, hi = float(setup_s.norm["knob_low"][j2]), float(setup_s.norm["knob_high"][j2])
    l2 = np.clip(r["l2_ref"] + np.asarray(mc["L2_scan_vals_deg"]), lo, hi)
    mc2 = {**mc, "L2_scan_vals_deg": (l2 - r["l2_ref"]).tolist()}
    tmp = OUT / "smoke" / f"machine_config_{r['dataset']}.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(mc2))
    return conditioning(setup_s, {**cfg_r, "machine_config": str(tmp)})


def weights(tgts):
    """Noise weights over ALL sessions' targets (load_targets' rule, one median for the batch)."""
    fl = torch.cat([t["floors"] for t in tgts], 1)
    fmed = float(torch.nanmedian(fl))
    of = torch.cat([t["off_floors"] for t in tgts], 0)
    ofmed = float(torch.nanmedian(of))
    for t in tgts:
        t["weights"] = (fmed / t["floors"].clamp_min(fmed)).nan_to_num(0.0)
        t["off_weights"] = (ofmed / t["off_floors"].clamp_min(ofmed)).nan_to_num(0.0)


MODEL = D3.MODEL                  # --model: cnf_wide (c_b3w_ema), cnf_wide2 (c_b3w2_ema), cnf_f_ctrl, cnf_f


def fit_knob_names(keys):
    """The fitted knobs: ALL31, with sigma_t_ps replaced by the two pulse lengths on a Stage F bundle."""
    names = list(ALL31) if SIGT_W not in keys else [k for k in ALL31 if k != "sigma_t_ps"] + [SIGT_W, SIGT_D]
    if "S1ER_dkG" in keys:              # Stage G MFFF frame: the FF quads are segment settings; the BC20 inputs are new
        names = [k for k in names if k in keys] + [k for k in MFFF_NEW + tuple(EFB_SIGMA) if k in keys]
    return [k for k in names if k not in FREEZE_KNOBS]


def center_bounds(s, base, every=False):
    """Pulse-length bounds about the session's own centre (base row), so u = base + delta spans exactly the box
    (subset_setup bounds about the bundle baseline: E331's centre would sit 0.07 ps above its lower wall).
    every (--box-bounds): the same for every fitted input, from the rows' smallest / largest base value."""
    f = float(s.bound_norm[0]) / 0.5
    lo, hi = s.bound_lo.clone(), s.bound_hi.clone()
    for k in (s.fit_knobs if every else (SIGT_W, SIGT_D)):
        if k in s.fit_knobs:
            j = s.fit_knobs.index(k)
            u = base[:, s.knob_index[j]]
            lo[j], hi[j] = f * float(u.min()), f * (1.0 - float(u.max()))
    s.bound_lo, s.bound_hi = lo, hi
    return s


def hard_bounds(s, n_sigma, names):
    """Tanh bounds of the inputs `names` narrowed to n_sigma prior sigma about the base row (never beyond the box)."""
    lo, hi = s.bound_lo.clone(), s.bound_hi.clone()
    for k in names:
        if k in s.fit_knobs:
            j = s.fit_knobs.index(k)
            b = n_sigma * float(s.sigma_norm[j])
            lo[j], hi[j] = min(float(lo[j]), b), min(float(hi[j]), b)
    s.bound_lo, s.bound_hi = lo, hi
    return s


def session_model(model, sname, runs, cfg_d2, mode, device, seed):
    cfg, setup, _ = get_setup(model, device)
    cfg = {**cfg, "n_particles": N_PARTICLES}
    names = fit_knob_names(setup.norm["knob_keys"])
    s_setup = session_setup(setup, sname)
    base, ridx, scan, tgt, meta, rc = build(sname, runs, s_setup, cfg, mode, device)
    cfg_s = cfg_d2
    if is_mfff(s_setup.norm):          # Stage G: per-session S20 prior widths
        cfg_s = {**cfg_d2, "sigma_phys": {**cfg_d2["sigma_phys"], **{k: sg for k, (_, sg) in S20[sname]["cnf"].items()}}}
    if sname in SIGMA_OVERRIDE:
        cfg_s = {**cfg_s, "sigma_phys": {**cfg_s["sigma_phys"], **SIGMA_OVERRIDE[sname]}}
    s = center_bounds(subset_setup(s_setup, names, cfg_s), base, every=sname in BOX_BOUNDS)
    if sname in HARD_SIGMA:
        s = hard_bounds(s, HARD_SIGMA[sname], EFB_SIGMA)
    if sname in HARD_SIGMA_INPUTS:
        s = hard_bounds(s, HARD_SIGMA_INPUTS[sname], s.fit_knobs)
    if CHARGE_MODEL == "pulses":
        s.charges = charges_from_pulses(s.norm, device)
    m = ForwardModel(s, base, session_voltage(cfg, s_setup, sname), n_particles=N_PARTICLES,
                     fit_veff=sname in VEFF_SIGMA or sname in VEFF_BOUND,
                     scan_deg=scan, anchor="none", image_anchor=True, l2ref_nuisance=True,
                     l1ref_nuisance=True, seed=seed, base_off_norm=base, latent_mode="mean" if s.latent_dim else None,   # None: a flow without a beam latent
                     row_center=True, fit_blur=True, run_idx=ridx.to(device), run_gain=RUN_GAIN,
                     beam_frame=BEAM_FRAME, row_center_rows=None if bool(rc.all()) else rc).to(device)
    m.session = sname
    if m.mfff:                         # Stage G: the session's FF segment settings and prior widths
        ffb, ffs = ({k: v[i] for k, v in S20[sname]["ff"].items()} for i in (0, 1))
        if sname in FF_CORR_ZERO:
            ffb.update({k: 0.0 for k in FF_CORRECTORS}), ffs.update({k: FF_CORR_ZERO[sname] for k in FF_CORRECTORS})
            if sname in HARD_SIGMA:
                m.set_ff_bound({k: HARD_SIGMA[sname] for k in FF_CORRECTORS})
        if sname in HARD_SIGMA_INPUTS:     # every FF setting, the correctors at the tighter of the two limits
            b0 = dict(zip(m.ff_keys, m.ff_bound.tolist())) if getattr(m, "ff_bound", None) is not None else {}
            m.set_ff_bound({k: min(b0.get(k, float("inf")), HARD_SIGMA_INPUTS[sname]) for k in m.ff_keys})
        m.set_ff(ffb, ffs)
    if sname in L1_SESSION_SIGMA:
        m.attach_l1_session(L1_SESSION_SIGMA[sname], L1_SESSION_MU.get(sname, 0.0))
    if sname in L1_EPISODES:
        sp = L1_EPISODES[sname]
        ep, base_deg, t_h, m.l1_episode_names = l1_episode_arrays(sp, runs)
        assert len(ep) == m.l1_shift_deg.numel(), "one episode entry per run"
        m.attach_l1_episodes(ep, base_deg, t_h, sp["resid_sigma_deg"], sp["drift_mu_deg_h"], sp["drift_sigma_deg_h"])
    if sname in L2_SESSION:
        m.attach_l2_session(*L2_SESSION[sname])
    if sname in VEFF_BOUND:
        m.veff_bound = VEFF_BOUND[sname]
    if sname in GAIN_SIGMA:
        m.l2_gain_sigma = GAIN_SIGMA[sname]
    if sname in GAIN_CENTRE:
        m.l2_gain_centre_m1 = GAIN_CENTRE[sname] - 1.0
    if sname in HARD_SIGMA:
        m.l2_gain_bound, m.session_bound = HARD_SIGMA[sname] * m.l2_gain_sigma, HARD_SIGMA[sname]
    if sname in FREEZE_RUN_L2:
        m.l2_shift_deg.requires_grad_(False)
        m.l2_gain_m1.requires_grad_(False)
    return cfg, m, tgt, meta


def make_models(sessions, variant, mode, device, seed=0):
    cfg_d2 = yaml.safe_load(D3.CFG_D2.read_text())
    cfg_d2["sigma_phys"] = {**cfg_d2["sigma_phys"], SIGT_W: SIGT_SIGMA_PS, SIGT_D: SIGT_SIGMA_PS, **EFB_SIGMA,
                            **({DELAY_KEY: E331_DELAY["sigma_ps"]} if E331_DELAY else {})}
    models, tgts, metas, runs_of = [], [], [], []
    for sname in sessions:
        runs = SESSIONS[sname]()
        cfg, m, tgt, meta = session_model(MODEL, sname, runs, cfg_d2, mode, device, seed)
        models.append(m), tgts.append(tgt), metas.append(meta), runs_of.append(runs)
    weights(tgts)
    tie(models, variant)
    if MODEL2:
        attach_twin(models[0], sessions, runs_of[0], cfg_d2, mode, device, seed)
    return cfg, cfg_d2, models, tgts, metas, runs_of


def attach_twin(m, sessions, runs, cfg_d2, mode, device, seed):
    """Two-surrogate fit: m.twin = the same session through MODEL2, sharing every one of m's own parameters (machine
    inputs, per-run settings, session offsets, streak, blur, spectrometer tweaks), so only the surrogate differs."""
    assert len(sessions) == 1, "--model2: one session"
    _, setup, _ = get_setup(MODEL, device)
    _, setup2, _ = get_setup(MODEL2, device)
    for k in ("knob_keys", "knob_low", "knob_high"):
        assert list(setup.norm[k]) == list(setup2.norm[k]), f"--model2: {k} differs, the inputs would not be the same"
    _, tw, _, _ = session_model(MODEL2, sessions[0], runs, cfg_d2, mode, device, seed)
    assert tw.s.fit_knobs == m.s.fit_knobs, "--model2: fitted inputs differ"
    assert float(tw.v_nominal) == float(m.v_nominal), "--model2: nominal TCAV voltage differs"
    for k, p in m._parameters.items():
        if p is not None:
            setattr(tw, k, p)
    assert all(tw._parameters[k] is p for k, p in m._parameters.items() if p is not None)
    m.__dict__["twin"] = tw            # not a submodule: state_dict / parameters stay the primary's


def tie(models, variant):
    """Share parameter tensors across the session models (see module docstring)."""
    m0 = models[0]
    names = m0.s.fit_knobs
    for m in models[1:]:
        m.blur_u = m0.blur_u
        if variant == "A":
            m.delta_raw, m.dtr = m0.delta_raw, m0.dtr
    if len(models) > 1 and variant == "A":
        own = set(SESSION_KNOBS_A) | set(SESSION_KNOBS_EXTRA)
        assert set(SESSION_KNOBS_EXTRA) <= set(names), f"--session-knobs not fitted inputs: {sorted(set(SESSION_KNOBS_EXTRA) - set(names))}"
        mask = [n in own for n in names]
        for m in models:
            m.attach_session_knobs(mask)


def unique_params(models):
    seen, out = set(), []
    for m in models:
        for p in m.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p)), out.append(p)
    return out


def jitter(models, rng, variant):
    """Restart jitter, in the D3 order for a single session (delta_raw, dtr, L1 shifts)."""
    with torch.no_grad():
        m0 = models[0]
        m0.delta_raw.copy_(torch.tensor(rng.normal(0.0, 0.3, size=m0.delta_raw.shape)))
        m0.dtr.copy_(torch.tensor(rng.normal(0.0, 0.005, size=(3,))))
        for k, m in enumerate(models):
            if k and variant == "B":
                m.delta_raw.copy_(torch.tensor(rng.normal(0.0, 0.3, size=m.delta_raw.shape)))
                m.dtr.copy_(torch.tensor(rng.normal(0.0, 0.005, size=(3,))))
            if getattr(m, "l1_ep_idx", None) is not None:      # episode L1: jitter the residuals instead
                m.l1_ep_resid_deg.copy_(torch.tensor(rng.normal(0.0, 0.1, size=m.l1_ep_resid_deg.shape)))
            else:
                m.l1_shift_deg.copy_(torch.tensor(rng.normal(0.0, 0.5, size=m.l1_shift_deg.shape)))
            if getattr(m, "sess_mask", None) is not None:
                m.delta_sess_raw.copy_(torch.where(m.sess_mask, m0.delta_raw, torch.zeros_like(m0.delta_raw)))


# ----------------------------------------------------------------------------- loss
def knob_prior(models, variant):
    """Knob ridge: every distinct knob value counted once."""
    m0 = models[0]
    if getattr(m0, "sess_mask", None) is None:       # one session, or variant B: each model's own knobs
        return sum(((m.delta_norm / m.s.sigma_norm) ** 2).sum() for m in models) if variant == "B" or len(models) == 1 \
            else ((m0.delta_norm / m0.s.sigma_norm) ** 2).sum()
    shared = (m0.bounded(m0.delta_raw) / m0.s.sigma_norm) ** 2
    l = shared[~m0.sess_mask].sum()
    for m in models:
        l = l + ((m.bounded(m.delta_sess_raw) / m.s.sigma_norm) ** 2)[m.sess_mask].sum()
    return l


def input_pulls(m):
    """(names, pulls in prior sigma) of a model's fitted machine inputs: the surrogate inputs, then the MFFF frame's
    FF segment settings ("ff:<name>"), the order of stageG_e331_jacobian.py's directions."""
    names = list(m.s.fit_knobs) + ([f"ff:{k}" for k in m.ff_keys] if getattr(m, "mfff", False) else [])
    p = m.delta_norm / m.s.sigma_norm
    if getattr(m, "mfff", False):
        p = torch.cat([p, m.ff_pulls()])
    return names, p


def subspace_pulls(models):
    """Joint input coordinates of a shared-state (variant A) fit (stageG_joint_jacobian.py): the E331 model's input
    pulls (input_pulls; the shared inputs in E331 prior sigma), then each other day's own inputs, its session knobs
    and FF settings, as "<session>:<name>". One E331 model alone: input_pulls."""
    by = {m.session: m for m in models}
    names, p = input_pulls(by["E331"])
    names, ps = list(names), [p]
    for s, m in by.items():
        if s == "E331":
            continue
        n2, p2 = input_pulls(m)
        mask = getattr(m, "sess_mask", None)
        sel = [i for i, k in enumerate(n2)
               if k.startswith("ff:") or (mask is not None and i < len(mask) and bool(mask[i]))]
        names += [f"{s}:{n2[i]}" for i in sel]
        ps.append(p2[sel])
    return names, torch.cat(ps)


def subspace_penalty(models):
    """SUBSPACE (Stage G identifiability study, Ryan 11-08): WEIGHT x |p - V V^T p|^2 for the input pulls p of a
    one-day fit's model (of the E331 model when a one-day file is given to a fit of several days),
    V = the identified directions (orthonormal columns, pull units). A joint file (stageG_joint_jacobian.py,
    names "E300:...") takes p = subspace_pulls over all the sessions' models."""
    if SUBSPACE is None:
        return 0.0
    names, V, w = SUBSPACE
    if any(k.startswith("E300:") for k in names):
        n, p = subspace_pulls(models)
        assert n == names, "subspace file inputs differ from the fit's"
        Vt = V.to(p)
        return w * (p - Vt @ (Vt.T @ p)).pow(2).sum()
    out = 0.0
    for m in models:
        if m.session != "E331" and len(models) > 1:     # a one-day file in a fit of several days: the E331 model only.
            continue                                    # In a one-day fit it restricts that day's model (11-26: before, an
        n, p = input_pulls(m)                           # E300-only fit was left unrestricted)
        assert n == names, "subspace file inputs differ from the fit's"
        Vt = V.to(p)
        out = out + w * (p - Vt @ (Vt.T @ p)).pow(2).sum()
    return out


def chunk_loss(m, t, rows, ntot, w_q, w_off):
    r_sep = t["sep"][:, rows]
    use_sep = W_SEP > 0 and bool(torch.isfinite(r_sep).any())
    if use_sep:
        imgs, splits, off, sep = m.forward_full(rows=rows, sep_cal_scaled=E331_CAL_SCALED)
    else:
        imgs, splits, off = m.forward_full(rows=rows)
    per_img = (imgs - t["images"][:, rows]).abs().mul(t["mask"]).sum(dim=(-2, -1)) * t["weights"][:, rows]
    l = per_img.sum() / (2 * ntot)
    if use_sep:
        ok = torch.isfinite(r_sep)
        r0 = r_sep.nan_to_num(0.0)
        l = l + W_SEP * (((sep - r0) / (SEP_REL * r0 + SEP_ABS_UM)) ** 2 * ok).sum() / ntot
    # nan_to_num: single-sign E331 runs have NaN split targets in the empty slot (weight 0);
    # NaN * 0 made the logged loss NaN (the gradient was already 0 there)
    d_split = ((splits - t["splits"][:, rows]).abs() * (t["weights"][:, rows] > 0)).nan_to_num(0.0)
    l = l + w_q * d_split.sum() / (2 * ntot)
    d_off = (off - t["off"][rows]).abs().sum(dim=(-2, -1)) * t["off_weights"][rows]
    return l + w_off * d_off.sum() / ntot


def fit_multi(models, tgts, cfg, cfg_d2, iters, variant, seed=0, lr=0.04):
    lam, lam_cal = float(LAMBDA_REACH or cfg_d2["lambda_reach"]), float(cfg_d2["lambda_cal"])
    w_q, w_off = float(cfg.get("w_charge_split", 0.1)), float(cfg.get("w_off", 0.1))
    params = unique_params(models)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    hist = []
    for i in range(iters):
        opt.zero_grad()
        sels = []
        sub = SUBSET and i < iters * (1.0 - SUBSET_TAIL)
        for m in models:
            B = m.base.shape[0]
            sels.append(np.sort(rng.permutation(B)[:max(1, int(round(SUBSET * B)))]) if sub else np.arange(B))
        ntot = sum(len(s) for s in sels)
        tot = 0.0
        for m, t, sel in zip(models, tgts, sels):
            pair = [(m, 1.0)] if getattr(m, "twin", None) is None else [(m, 0.5), (m.twin, 0.5)]
            for lo in range(0, len(sel), CHUNK):
                rows = sel[lo:lo + CHUNK].tolist()
                for mm, w in pair:
                    l = w * chunk_loss(mm, t, rows, ntot, w_q, w_off)
                    l.backward()
                    tot += float(l.detach())
        l_nuis = sum(_nuisance_prior(m, D3.L2_SIGMA_DEG, None, None, None, None, D3.L1_SIGMA_DEG) for m in models)
        l_cal = sum(_nuisance_prior(m, 0.0, NU_Y_SIGMA.get(m.session, cfg.get("nu_y_prior_sigma")), None, None,
                                    cfg.get("dtr_prior_sigma_frac") if (k == 0 or variant == "B") else None,
                                    D3.L1_SIGMA_DEG, latent=False) for k, m in enumerate(models))
        l_sess = sum((((m.l1_session() - m.l1_session_mu) / m.l1_session_sigma) ** 2) for m in models
                     if getattr(m, "l1_session_deg", None) is not None)
        l_sess = l_sess + sum((((m.l2_session() - m.l2_session_mu) / m.l2_session_sigma) ** 2) for m in models
                              if getattr(m, "l2_session_deg", None) is not None)
        l_sess = l_sess + sum(((m.veff_fraction() / VEFF_SIGMA[m.session]) ** 2) for m in models if m.session in VEFF_SIGMA)
        l_ff = sum(m.ff_chi2() for m in models)                    # Stage G: FF segment settings (0 otherwise)
        pen = (lam * (knob_prior(models, variant) + l_nuis + l_sess + l_ff) + lam_cal * l_cal
               + lam_cal * models[0].blur_chi2() + subspace_penalty(models))
        pen.backward()
        img_part = tot
        tot += float(pen.detach())
        opt.step()
        sched.step()
        hist.append((tot, img_part))
    return hist


def evaluate(models, tgts, cfg):
    out = []
    for m, t in zip(models, tgts):
        out.append(eval_loss_chunked(m, t["images"], t["splits"], mask=t["mask"], step_weights=t["weights"],
                                     targets_off=t["off"], off_step_weights=t["off_weights"],
                                     w_off=float(cfg.get("w_off", 0.1)), chunk=2 * CHUNK))
    return out


STATE_KEYS = ("delta_raw", "delta_sess_raw", "dtr", "log_nu_y", "l2_shift_deg", "l1_shift_deg", "l2_gain_m1",
              "blur_u", "l1_session_deg", "l2_session_deg", "veff_frac", "ff_pull", "l1_ep_resid_deg", "l1_drift_deg_h")


def state(models):
    return [{k: v.detach().cpu().tolist() for k, v in m.state_dict().items() if k in STATE_KEYS} for m in models]


def init_states(paths):
    """Single-session states from fit JSONs (best restart) or probe JSONs; the shared blur comes from the first."""
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        st = d["state"] if "state" in d else min(d["fits"], key=lambda q: q["final_img_loss"])["state"]
        assert len(st) == 1, f"{p}: not a single-session state"
        out.append(dict(st[0]))
    for st in out[1:]:
        st.pop("blur_u", None)
    return out


def init_gains(models, paths):
    """After load_state from --init-state files: keep each run's scan GAIN, not the raw parameter, when the start
    state was made with another gain centre or hard limit than this fit's (the raw l2_gain_m1 is the tanh argument
    about the centre). Gains beyond this fit's limit start at 0.9 of it, where the tanh still has a gradient."""
    for m, p in zip(models, paths):
        sp = json.loads(Path(p).read_text()).get("session_priors")
        if sp is None or m.l2_gain_m1.dim() == 0:
            continue                                   # a bare state (probe / projected start): taken as this fit's own
        c0 = sp.get("gain_centre", {}).get(m.session, 1.0) - 1.0
        b0 = (sp["hard_sigma"][m.session] * sp.get("gain_sigma", {}).get(m.session, 0.25)
              if m.session in sp.get("hard_sigma", {}) else None)
        if c0 == m.l2_gain_centre_m1 and b0 == m.l2_gain_bound:
            continue
        with torch.no_grad():
            raw = m.l2_gain_m1
            g = c0 + (raw if b0 is None else b0 * torch.tanh(raw / b0))            # gain - 1 as the start state had it
            d = g - m.l2_gain_centre_m1
            b = m.l2_gain_bound
            m.l2_gain_m1.copy_(d if b is None else b * torch.atanh((d / b).clamp(-0.9, 0.9)))


def configure_from_fit(d):
    """Set this module's settings as the fit that wrote the fit JSON `d` had them (model, frame, session priors,
    streak bound, frozen per-run L2, E300 windows), so make_models + load_state rebuild its models (diagnostics)."""
    global MODEL, RUN_GAIN, BEAM_FRAME, N_PARTICLES, CHUNK, W_SEP, E331_TARGETS_DIR, CHARGE_MODEL, ROW_CORRECTION
    MODEL, RUN_GAIN, BEAM_FRAME = d["model"], d["run_gain"], d.get("beam_frame", False)
    CHARGE_MODEL = d.get("charge_model", "input")
    ROW_CORRECTION = d.get("row_correction", True)
    E331_TARGETS_DIR = d.get("e331_targets")
    N_PARTICLES, CHUNK, W_SEP = d["n_particles"], d["chunk"], d.get("sep_term", {}).get("w_sep", W_SEP)
    tags, win = d.get("targets_tag_e300", "_streak0.6"), d.get("e300_windows", "step_selection.json")
    SESSIONS["E300"] = lambda: e300_runs(tags, win)
    sp = d.get("session_priors", {})
    L2_SESSION.clear(), L1_SESSION_MU.clear(), VEFF_SIGMA.clear(), VEFF_BOUND.clear(), FREEZE_RUN_L2.clear()
    GAIN_SIGMA.clear(), GAIN_SIGMA.update(sp.get("gain_sigma", {}))
    GAIN_CENTRE.clear(), GAIN_CENTRE.update(sp.get("gain_centre", {}))
    Q6E_KG.clear(), Q6E_KG.update(sp.get("q6e_kG", {}))            # fits before 11-19: bundle baseline in every session
    HARD_SIGMA.clear(), HARD_SIGMA.update(sp.get("hard_sigma", {}))
    HARD_SIGMA_INPUTS.clear(), HARD_SIGMA_INPUTS.update(sp.get("hard_sigma_inputs", {}))
    FF_CORR_ZERO.clear(), FF_CORR_ZERO.update(sp.get("ff_correctors_zero", {}))
    E331_DELAY.clear(), E331_DELAY.update(sp.get("e331_delay", {}))
    E300_PEG.clear(), E300_PEG.update(sp.get("e300_peg", {}))
    BASE_OVERRIDE.clear(), BASE_OVERRIDE.update(sp.get("base_override", {}))
    SIGMA_OVERRIDE.clear(), SIGMA_OVERRIDE.update(sp.get("sigma_override", {}))
    BOX_BOUNDS.clear(), BOX_BOUNDS.update(sp.get("box_bounds", []))
    SESSION_KNOBS_EXTRA[:] = sp.get("session_knobs", [])
    for k, v in sp.get("pulse_lengths_ps", {}).get("centre_W_D", {}).items():
        SIGT_CENTRE_PS[k] = tuple(v)
    EFB_SIGMA.update(sp.get("efb_sigma", EFB_SIGMA_1117))
    L1_EPISODES.clear(), L1_EPISODES.update(sp.get("l1_episodes", {}))
    L2_SESSION.update({k: tuple(v) for k, v in sp.get("l2", {}).items()})
    if "l1" in sp:
        L1_SESSION_SIGMA.clear()
        for k, (mu, sg) in sp["l1"].items():
            L1_SESSION_MU[k], L1_SESSION_SIGMA[k] = mu, sg
    VEFF_SIGMA.update(sp.get("veff_sigma", {}))
    VEFF_BOUND.update(sp.get("veff_bound", {}))
    FREEZE_RUN_L2.update(sp.get("freeze_run_l2", []))
    FREEZE_KNOBS.clear(), FREEZE_KNOBS.update(sp.get("freeze_knobs", []))


def load_state(models, st):
    for m, s in zip(models, st):
        bad = m.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in s.items()}, strict=False)
        assert not bad.unexpected_keys, bad.unexpected_keys
        if getattr(m, "l1_ep_idx", None) is not None:    # a per-run state warm-starting an episode fit: shifts unused
            with torch.no_grad():
                m.l1_shift_deg.zero_()


def summary(models, runs_of, metas):
    out = {}
    for m, runs, meta in zip(models, runs_of, metas):
        g = (1.0 + m.l2_gain_minus1().detach()).cpu().reshape(-1).tolist()
        g = g * len(runs) if len(g) == 1 else g
        l1s = float(m.l1_session()) if getattr(m, "l1_session_deg", None) is not None else 0.0
        l2s = float(m.l2_session()) if getattr(m, "l2_session_deg", None) is not None else 0.0
        l1r = m.l1_run_shift_deg().detach().cpu()
        epi = getattr(m, "l1_ep_idx", None)
        for j, r in enumerate(runs):
            mc = json.loads(Path(MC.format(r["dataset"])).read_text())
            out[f"{meta[0]['session']}/{r['run']}"] = {
                "l1_deg": float(r.get("l1_anchor_deg", mc["L1_anchor_deg"])) + float(l1r[j]) + l1s, "l1_session_deg": l1s,
                **({"l1_episode": m.l1_episode_names[int(epi[j])], "l1_episode_resid_deg":
                    float(m.l1_ep_resid_deg[int(epi[j])]), "l1_drift_deg_h": float(m.l1_drift_deg_h)}
                   if epi is not None else {}),
                "l2_ref_deg": r["l2_ref"] + float(m.l2_shift_deg[j]) + l2s, "l2_session_deg": l2s, "l2_gain": g[j],
                "pivot_scan_deg": r.get("pivot_scan_deg", 0.0),
                "l2_at_pivot_deg": r["l2_ref"] + r.get("pivot_scan_deg", 0.0) + float(m.l2_shift_deg[j]) + l2s,
                "row_center": r.get("row_center", True),
                "nu_y": float(torch.exp(m.log_nu_y)), "v_eff_V": float(m.v_nominal * (1.0 + m.veff_fraction())),
                "veff_frac": float(m.veff_fraction())}
    pulls = {}
    for m, meta in zip(models, metas):
        p = (m.delta_norm / m.s.sigma_norm).detach().cpu().numpy()
        pulls[meta[0]["session"]] = dict(zip(m.s.fit_knobs, map(float, p)))
    ff = {meta[0]["session"]: {k: {"value": float(v), "pull": float(p)} for k, v, p in
                               zip(m.ff_keys, m.ff_values().detach().cpu(), m.ff_pulls().detach().cpu())}
          for m, meta in zip(models, metas) if getattr(m, "mfff", False)}
    return {"per_run": out, "pulls": pulls, "blur_px": models[0].blur_sigma_px().detach().cpu().tolist(),
            **({"ff": ff} if ff else {})}


@torch.no_grad()
def score_full(st, sessions, variant, device):
    _, _, models, tgts, metas, _ = make_models(sessions, variant, "full", device)
    load_state(models, st)
    rows = []
    for m, t, meta in zip(models, tgts, metas):
        tv, tv_off, sm, sr = [], [], [], []
        for lo in range(0, m.base.shape[0], 2 * CHUNK):
            r = list(range(lo, min(lo + 2 * CHUNK, m.base.shape[0])))
            has_sep = bool(torch.isfinite(t["sep"][:, r]).any())
            if has_sep:      # E331: also the model separation in the target slot (diagnostic)
                imgs, _, off, sep = m.forward_full(rows=r, sep_cal_scaled=E331_CAL_SCALED)
            else:
                imgs, _, off = m.forward_full(rows=r)
            per = (imgs - t["images"][:, r]).abs().sum(dim=(-2, -1))             # (2, rows)
            has = (t["images"][:, r].sum(dim=(-2, -1)) > 0).to(per.dtype)          # signs with a target
            tv.append(((per * has).sum(0) / has.sum(0).clamp_min(1.0)).cpu())
            tv_off.append((off - t["off"][r]).abs().sum(dim=(-2, -1)).cpu())
            sr.append(torch.nanmean(t["sep"][:, r], 0).cpu())                     # NaN without a target
            sm.append(((sep * has).sum(0) / has.sum(0).clamp_min(1.0)).cpu() if has_sep
                      else torch.full((len(r),), float("nan"), dtype=torch.float64))
        tv, tv_off = torch.cat(tv).numpy(), torch.cat(tv_off).numpy()
        sm, sr = torch.cat(sm).numpy(), torch.cat(sr).numpy()
        rows += [{**q, "tv": float(v), "tv_off": float(o), "sep_model_um": float(a), "sep_meas_um": float(b)}
                 for q, v, o, a, b in zip(meta, tv, tv_off, sm, sr)]
    return rows


def main():
    global N_PARTICLES, CHUNK, SUBSET, SUBSET_TAIL, MODEL, RUN_GAIN, SMOKE, BEAM_FRAME, W_SEP, E331_TARGETS_DIR, SUBSPACE, CHARGE_MODEL, ROW_CORRECTION
    global LAMBDA_REACH, MODEL2
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=["E300", "E331"])
    ap.add_argument("--variant", choices=["A", "B"], default="A")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--iters", type=int, default=D3.ITERS)
    ap.add_argument("--n-particles", type=int, default=N_PARTICLES)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--subset-frac", type=float, default=None)
    ap.add_argument("--subset-tail", type=float, default=SUBSET_TAIL, help="last fraction of iterations on all steps")
    ap.add_argument("--targets-tag", default="_streak0.6", help="E300 targets suffix ('' = the D3 targets)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--model", default=MODEL, help="cnf_wide (c_b3w_ema), cnf_wide2 (c_b3w2_ema), cnf_f_ctrl (c_b3w2f_ema), cnf_f (c_f_ema), cnf_g_early (c_g_early_ema, MFFF)")
    ap.add_argument("--shared-gain", action="store_true", help="one L2 scan gain per session (D3 J_win)")
    ap.add_argument("--smoke", action="store_true", help="code-path check: in-box steps only (6 per run)")
    ap.add_argument("--beam-frame", action="store_true", help="render window centred on the beam, not the screen axis")
    ap.add_argument("--charge-model", choices=("input", "pulses"), default="input",
                    help="charge of each bunch: input = share is the drive-fraction input; pulses = from pulse heights and lengths, as the simulation")
    ap.add_argument("--no-row-correction", action="store_true",
                    help="no row correction on any side: measured targets variant 'none', the model's row correction off")
    ap.add_argument("--w-sep", type=float, default=W_SEP, help="weight of the E331 drive-witness separation term (0 = off)")
    ap.add_argument("--init-state", nargs="+", default=None,
                    help="one single-session fit or probe JSON per session (--sessions order); restart --seed0 starts there")
    ap.add_argument("--l2-session", nargs=3, action="append", default=[], metavar=("SESSION", "MU", "SIGMA"),
                    help="Stage F 3(b): fitted per-session L2 offset [deg] with prior N(MU, SIGMA), e.g. E331 6 2")
    ap.add_argument("--l1-session", nargs=3, action="append", default=[], metavar=("SESSION", "MU", "SIGMA"),
                    help="per-session L1 offset prior N(MU, SIGMA) (default E331 N(0, 5))")
    ap.add_argument("--l1-episodes", action="append", default=[], metavar="SESSION",
                    help="one L1 per BC11-BLEN episode (logbook setting + residual + drift) instead of per-run shifts")
    ap.add_argument("--l1-episode-priors", nargs=3, type=float, default=list(L1_EPISODE_PRIORS),
                    metavar=("RESID_SIGMA", "DRIFT_MU", "DRIFT_SIGMA"), help="[deg], [deg/h], [deg/h] (0.3 0 0; DRIFT_SIGMA 0 = drift free, started at DRIFT_MU)")
    ap.add_argument("--veff-sigma", nargs=2, action="append", default=[], metavar=("SESSION", "SIGMA"),
                    help="fit the session's TCAV voltage (streak calibration) with a fractional prior SIGMA")
    ap.add_argument("--veff-bound", nargs=2, action="append", default=[], metavar=("SESSION", "BOUND"),
                    help="hard bound on the session's fractional TCAV voltage (tanh), e.g. E331 0.10")
    ap.add_argument("--freeze-run-l2", action="append", default=[], metavar="SESSION",
                    help="fix the session's per-run L2 shifts at 0 and scan gains at 1 (session offsets still fitted)")
    ap.add_argument("--freeze-knobs", nargs="+", default=[], metavar="KNOB",
                    help="hold these knobs at the session base row (e.g. inputs constant in a bundle's training data)")
    ap.add_argument("--gain-sigma", nargs=2, action="append", default=[], metavar=("SESSION", "SIGMA"),
                    help="scan gain prior N(1, SIGMA) for the session's runs (default 0.25)")
    ap.add_argument("--gain-centre", nargs=2, action="append", default=[], metavar=("SESSION", "C"),
                    help="centre of the session's scan-gain prior (default 1); the hard limit of --hard-sigma is about it")
    ap.add_argument("--hard-sigma", nargs=2, action="append", default=[], metavar=("SESSION", "N"),
                    help="hard limits at N prior sigma on the session's scan gains, L1 / L2 session offsets and the "
                         "energy-feedback setpoints")
    ap.add_argument("--hard-sigma-inputs", nargs=2, action="append", default=[], metavar=("SESSION", "N"),
                    help="hard limits at N prior sigma on every fitted machine input of the session (surrogate inputs "
                         "and FF settings; never beyond the surrogate's box)")
    ap.add_argument("--e331-delay-tcav0", type=float, default=None, metavar="SIGMA",
                    help="E331 cathode delays matched to the injector TCAV (8.16 / 7.16 / 9.16 ps for the 8.8 / 7.9 / 10.3 "
                         "labels) with prior width SIGMA [ps]; default: the labels, width from the config (0.1 ps)")
    ap.add_argument("--ff-correctors-zero", nargs=2, action="append", default=[], metavar=("SESSION", "SIGMA"),
                    help="the session's four FF correctors centred on 0 with prior width SIGMA [kG.m] (not the readbacks)")
    ap.add_argument("--e331-targets", default=None, metavar="DIR",
                    help="known-answer E331 targets <DIR>/<run>.npz (repo-relative; stageG_truth_targets.py)")
    ap.add_argument("--subspace", nargs=2, default=None, metavar=("FILE", "WEIGHT"),
                    help="penalize the E331 input pulls outside the directions in FILE (stageG_e331_jacobian.py)")
    ap.add_argument("--lambda-reach", type=float, default=None, help="knob-prior weight (config: 1e-4)")
    ap.add_argument("--model2", default=None, help="two-surrogate fit: a second surrogate (same input box), all fitted "
                                                   "parameters shared, image loss = the mean of both (one session)")
    ap.add_argument("--e300-windows", default="step_selection.json",
                    help="E300 window file in results/stageD3/ (step_selection_bmadsign.json = S2E compared at the Bmad sign of the image pairing)")
    ap.add_argument("--e300-bc14-peg", action="store_true",
                    help="E300 in the E331 convention: L2 reference and gain pivot at each run's BC14 peak, L1 from the klystron readbacks (E300_PEG_VALUES)")
    ap.add_argument("--pulse-lengths", nargs=3, action="append", default=[], metavar=("SESSION", "W_PS", "D_PS"),
                    help="centres of the witness / drive laser pulse lengths of a session (default SIGT_CENTRE_PS)")
    ap.add_argument("--base", nargs=3, action="append", default=[], metavar=("SESSION", "KEY", "VALUE"),
                    help="base-row value (prior centre) of a surrogate input for a session, in the input's own units")
    ap.add_argument("--sigma", nargs=3, action="append", default=[], metavar=("SESSION", "KEY", "VALUE"),
                    help="prior width of a surrogate input for a session, in the input's own units")
    ap.add_argument("--box-bounds", action="append", default=[], metavar="SESSION",
                    help="ranges of every fitted input end at the surrogate's box as seen from the session's base row")
    ap.add_argument("--session-knobs", nargs="+", default=[], metavar="KEY",
                    help="variant A: surrogate inputs kept per session besides charge, delay and the two pulse lengths")
    args = ap.parse_args()
    SESSION_KNOBS_EXTRA[:] = args.session_knobs
    for sn, k, v in args.sigma:
        SIGMA_OVERRIDE.setdefault(sn, {})[k] = float(v)
    BOX_BOUNDS.update(args.box_bounds)
    for sn, k, v in args.base:
        BASE_OVERRIDE.setdefault(sn, {})[k] = float(v)
    if args.e300_bc14_peg:
        E300_PEG.update(E300_PEG_VALUES)
    for sn, w, dl in args.pulse_lengths:
        SIGT_CENTRE_PS[sn] = (float(w), float(dl))
    N_PARTICLES, CHUNK, SUBSET, SUBSET_TAIL = args.n_particles, args.chunk, args.subset_frac, args.subset_tail
    MODEL, RUN_GAIN, SMOKE, BEAM_FRAME, W_SEP = args.model, not args.shared_gain, args.smoke, args.beam_frame, args.w_sep
    CHARGE_MODEL = args.charge_model
    ROW_CORRECTION = not args.no_row_correction
    SESSIONS["E300"] = lambda: e300_runs(args.targets_tag, args.e300_windows)
    for sn, mu, sg in args.l2_session:
        L2_SESSION[sn] = (float(mu), float(sg))
    for sn, sg in args.gain_sigma:
        GAIN_SIGMA[sn] = float(sg)
    for sn, c in args.gain_centre:
        GAIN_CENTRE[sn] = float(c)
    for sn, n in args.hard_sigma:
        HARD_SIGMA[sn] = float(n)
    for sn, n in args.hard_sigma_inputs:
        HARD_SIGMA_INPUTS[sn] = float(n)
    for sn, sg in args.ff_correctors_zero:
        FF_CORR_ZERO[sn] = float(sg)
    if args.e331_delay_tcav0 is not None:
        E331_DELAY.update({"mode": "tcav0", "sigma_ps": float(args.e331_delay_tcav0),
                           "centres_ps": {str(k): v for k, v in E331_DELAY_TCAV0.items()}})
    for sn, mu, sg in args.l1_session:
        L1_SESSION_MU[sn], L1_SESSION_SIGMA[sn] = float(mu), float(sg)
    for sn in args.l1_episodes:
        rs, dm, ds = args.l1_episode_priors
        L1_EPISODES[sn] = {"file": L1_EPISODE_FILE[sn], "resid_sigma_deg": rs, "drift_mu_deg_h": dm, "drift_sigma_deg_h": ds}
    for sn, sg in args.veff_sigma:
        VEFF_SIGMA[sn] = float(sg)
    for sn, b in args.veff_bound:
        VEFF_BOUND[sn] = float(b)
    FREEZE_RUN_L2.update(args.freeze_run_l2)
    FREEZE_KNOBS.update(args.freeze_knobs)
    E331_TARGETS_DIR, LAMBDA_REACH, MODEL2 = args.e331_targets, args.lambda_reach, args.model2
    if args.subspace:
        sd = json.loads((REPO / args.subspace[0]).read_text())
        SUBSPACE = (sd["names"], torch.tensor(sd["directions"], dtype=torch.float64), float(args.subspace[1]))
    device = "cuda"
    tag = args.tag or f"{'+'.join(args.sessions)}_{args.variant}"
    path = OUT / "fits" / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"tag": tag, "sessions": args.sessions, "variant": args.variant, "model": MODEL, "run_gain": RUN_GAIN,
           "n_particles": N_PARTICLES,
           "chunk": CHUNK, "subset_frac": SUBSET, "subset_tail": SUBSET_TAIL, "targets_tag_e300": args.targets_tag, "e300_windows": args.e300_windows, "hyp": HYP, "beam_frame": BEAM_FRAME, "charge_model": CHARGE_MODEL, "row_correction": ROW_CORRECTION,
           "sep_term": {"w_sep": W_SEP, "rel": SEP_REL, "abs_um": SEP_ABS_UM, "features": SEP_FEATURES},
           "init_state": args.init_state, "e331_targets": E331_TARGETS_DIR,
           "subspace": {"file": args.subspace[0], "weight": float(args.subspace[1])} if args.subspace else None,
           "lambda_reach": LAMBDA_REACH, "model2": MODEL2,
           "session_priors": {"l2": L2_SESSION, "l1": {k: (L1_SESSION_MU.get(k, 0.0), v) for k, v in L1_SESSION_SIGMA.items()},
                              "veff_sigma": VEFF_SIGMA, "veff_bound": VEFF_BOUND, "freeze_run_l2": sorted(FREEZE_RUN_L2),
                              "gain_sigma": GAIN_SIGMA, "gain_centre": GAIN_CENTRE, "q6e_kG": Q6E_KG,
                              "hard_sigma": HARD_SIGMA, "efb_sigma": EFB_SIGMA,
                              "hard_sigma_inputs": HARD_SIGMA_INPUTS,
                              "ff_correctors_zero": FF_CORR_ZERO, "e331_delay": E331_DELAY, "e300_peg": E300_PEG, "base_override": BASE_OVERRIDE, "sigma_override": SIGMA_OVERRIDE,
                              "box_bounds": sorted(BOX_BOUNDS), "session_knobs": list(SESSION_KNOBS_EXTRA),
                              "freeze_knobs": sorted(FREEZE_KNOBS), "l1_episodes": L1_EPISODES,
                              "pulse_lengths_ps": {"centre_W_D": SIGT_CENTRE_PS, "sigma": SIGT_SIGMA_PS,
                                                   "note": "Stage F bundles only (pulls list them)"}},
           "e331": {"spectrometer": "Q0D <- LGPS 3141, Q2D <- 3091", "rowref_matched": E331_ROWREF_MATCHED,
                    "gain_pivot": "BC14 centre", "nu_y_sigma": NU_Y_SIGMA, "windows": "BC14 feedback cut"},
           "fits": [],
           "provenance": provenance(REPO / "configs" / "fit_stageD2W_15673.yaml")}
    best = None
    for s in range(args.seed0, args.seed0 + args.restarts):
        cfg, cfg_d2, models, tgts, metas, runs_of = make_models(args.sessions, args.variant, "win", device, seed=s)
        if args.init_state and s == args.seed0:
            st0 = init_states(args.init_state)
            assert len(models) == 1 or args.variant == "B" or all("delta_sess_raw" in q for q in st0), \
                "--init-state: one session, variant B, or states written for a bound fit (stageG_joint_start.py)"
            load_state(models, st0)
            init_gains(models, args.init_state)
        elif s:
            jitter(models, np.random.default_rng(1000 + s), args.variant)
        t0 = time.time()
        hist = fit_multi(models, tgts, cfg, cfg_d2, args.iters, args.variant, seed=s)
        ev = evaluate(models, tgts, cfg)
        n_img = [2 * m.base.shape[0] for m in models]
        img = sum(e["img"] * n for e, n in zip(ev, n_img)) / sum(n_img)
        res = {"seed": s, "final_img_loss": img, "loss_last": hist[-1][0], "fit_seconds": time.time() - t0,
               "loss_hist": [h[0] for h in hist], "img_hist": [h[1] for h in hist],
               "per_session_img": {mt[0]["session"]: e["img"] for e, mt in zip(ev, metas)},
               "per_image_tv": [np.asarray(e["per_image_tv"]).tolist() for e in ev], "meta": metas,
               "state": state(models), **summary(models, runs_of, metas)}
        if MODEL2:                     # the second surrogate's image loss at the same state
            res["per_session_img_model2"] = {mt[0]["session"]: e["img"] for e, mt in
                                             zip(evaluate([m.twin for m in models], tgts, cfg), metas)}
        out["fits"].append(res)
        print(f"{tag} restart {s}: img {img:.4f} ({', '.join(f'{k} {v:.4f}' for k, v in res['per_session_img'].items())}) "
              f"({res['fit_seconds'] / 60:.1f} min)", flush=True)
        if best is None or img < best["final_img_loss"]:
            best = res
        path.write_text(json.dumps(out, indent=1))
    rows = score_full(best["state"], args.sessions, args.variant, device)
    out["score_full"] = {"seed": best["seed"], "rows": rows, "summary": score_summary(rows, args.sessions)}
    path.write_text(json.dumps(out, indent=1))
    for k, v in out["score_full"]["summary"].items():
        print(f"  {k}: " + ", ".join(f"{c} {v[c]['tv']:.3f} (n {v[c]['n']}"
                                     + (f", sep model/meas {v[c]['sep_ratio_median']:.2f}" if v[c]["sep_ratio_median"] else "")
                                     + ")" for c in ("fit", "heldout", "outside") if v[c]["n"]), flush=True)


def score_summary(rows, sessions):
    """Per run: mean image TV over the fitted window steps, the held-out window steps, and every other
    step of the scan; streaked images averaged over the signs that have a target (E331 runs have one),
    the TCAV-off images for 16035."""
    spec = {(sname, r["run"]): r for sname in sessions for r in SESSIONS[sname]()}
    out = {}
    for (sname, run), r in spec.items():
        sel = [q for q in rows if q["session"] == sname and q["run"] == run]
        cat = lambda q: "fit" if q["step"] in r["window"] else "heldout" if q["step"] in r["heldout"] else "outside"
        key = "tv_off" if r["off_only"] else "tv"
        out[f"{sname}/{run}"] = {c: {"tv": float(np.mean([q[key] for q in sel if cat(q) == c])) if any(cat(q) == c for q in sel) else None,
                                     "n": sum(cat(q) == c for q in sel)} for c in ("fit", "heldout", "outside")}
        out[f"{sname}/{run}"]["image"] = "TCAV off" if r["off_only"] else "streaked (signs with a target)"
        for c in ("fit", "heldout", "outside"):        # model / measured separation (E331 streaked runs)
            rat = [q["sep_model_um"] / q["sep_meas_um"] for q in sel if cat(q) == c and q.get("sep_meas_um", 0) > 0]
            out[f"{sname}/{run}"][c]["sep_ratio_median"] = float(np.median(rat)) if rat else None
    return out


if __name__ == "__main__":
    main()
