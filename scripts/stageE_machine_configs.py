"""Stage E: machine_config.json for the E331 (2026-05-01) runs, in the Tier-1 schema
(twobunch-s2e-rl/scripts/xtcav_tier1_configs.py) so xtcav_sim_scan's step_overrides and the fit
read them unchanged.

Differences from E300, all from the run data or the E331 logbook (XTCAV_analysis/E331_DAQ):
  - L1 anchor = the run's median KLYS_LI11_{11,21} PACT readback (Stage D3 convention; the
    logbook setpoints differ from the readbacks by up to 1 deg), per-step deltas as Tier 1.
  - FF + spectrometer quads: the E331 DAQ records no S20 magnets, so the 06:40 05-01 setup from
    the logbook, mapped by the Tier-1 value_match supply table. Q19851/71 (not recorded) and
    B5D36 (no readback, nominal 10 GeV/c) take the E300 / widebox values.
  - extra keys: TCAV sign, PSDL, logged laser separation, injected charge, the BC14 BLEN peak.

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageE_machine_configs.py
-> XTCAV_analysis/sim2real/results/tier1_sim_scans/E331_<run>/machine_config.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/scripts")
from xtcav_tier1_configs import GOLDEN, MAP_VALUE_MATCH, OUT_ROOT, XTCAV_ROOT, med  # noqa: E402

RUNS = (16021, 16022, 16023, 16024, 16025, 16027, 16028, 16029, 16030, 16032, 16033, 16034, 16035, 16019)
LGPS_0640 = {3011: -72.19, 3311: -81.25, 3151: 99.23, 1910: 125.91, 3204: -234.51, 3031: 125.98,
             3141: -87.70, 3261: 168.05, 3091: -114.21}
SEPARATION_PS = {126.2: 8.8, 127.2: 7.9, 125.2: 10.3}          # logbook
E300_FIXED = {"B5D36GeVc": 10.0, "Q19851kG": -63.76369831734427, "Q19871kG": 42.49973382914174}
REGISTRY = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis/daq2npz/datasets.yaml")


def main():
    import yaml
    reg = yaml.safe_load(REGISTRY.read_text())["runs"]
    quads = {ele: {"kG": LGPS_0640[dev], "source": f"logbook 05-01 06:40 LI20:LGPS:{dev}",
                   "delta_vs_golden_pct": round(100 * (LGPS_0640[dev] - GOLDEN[ele]) / abs(GOLDEN[ele]), 2)}
             for ele, dev in MAP_VALUE_MATCH.items()}
    for run in RUNS:
        name = f"E331_{run}"
        d = sio.loadmat(str(XTCAV_ROOT / name / f"{name}.mat"), simplify_cells=True)["data_struct"]
        sc = d["scalars"]
        steps = np.asarray(sc["steps"], int)
        s11rf = sc["BSA_List_S11RF"]
        pact = np.nanmean([np.asarray(s11rf["KLYS_LI11_11_FB_FAST_PACT"], float),
                           np.asarray(s11rf["KLYS_LI11_21_FB_FAST_PACT"], float)], axis=0)
        anchor = med(pact)
        l1_delta = {int(s): float(np.nanmedian(pact[steps == s]) - anchor) for s in np.unique(steps)}
        b14 = np.asarray(sc["BSA_List_S14"]["BLEN_LI14_888_BRAW"], float)
        b14_step = [float(np.nanmedian(b14[steps == s])) for s in np.unique(steps)]
        tmit = np.asarray(sc["BSA_List_S10"]["TORO_IN10_431_TMIT"], float)
        r = reg.get(name, {})
        psdl = r.get("psdl_delay_ps")
        cfg = {
            "dataset": name,
            "comment": str(d["params"]["comment"]),
            "L1_anchor_deg": anchor,
            "L1_anchor_source": "median KLYS_LI11_{11,21}_FB_FAST_PACT (readback)",
            "L1_setpoint_logbook_deg": r.get("l1_setpoint_deg"),
            "L1_delta_per_step_deg": l1_delta,
            "L2_scan_vals_deg": np.asarray(d["params"]["scanVals"], float).tolist(),
            **E300_FIXED,
            "optics_source": "E331 logbook 06:40 FF/spectrometer setup; Q19851/71 and B5D36 = E300 / nominal",
            "quad_mappings": {"value_match": quads},
            "xtcav_voltage_V": 22e6,
            "xtcav_sign": r.get("xtcav_sign"),
            "psdl_delay_ps": psdl,
            "laser_separation_ps": SEPARATION_PS.get(psdl),
            "injected_charge_nC": float(np.nanmedian(tmit) * 1.602176634e-19 * 1e9),
            "bc14_blen_per_step": b14_step,
            "bc14_blen_peak_step": int(np.argmax(np.nan_to_num(b14_step, nan=-1)) + 1),
        }
        out = OUT_ROOT / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "machine_config.json").write_text(json.dumps(cfg, indent=2))
        print(f"{name}: L1 {anchor:.2f} (logbook {r.get('l1_setpoint_deg')}), sign {cfg['xtcav_sign']}, "
              f"PSDL {psdl} -> sep {cfg['laser_separation_ps']}, Q {cfg['injected_charge_nC']:.3f} nC, "
              f"BC14 peak step {cfg['bc14_blen_peak_step']} (scan {cfg['L2_scan_vals_deg'][cfg['bc14_blen_peak_step'] - 1]:+.2f})",
              flush=True)


if __name__ == "__main__":
    main()
