"""D1203 machine configs with the L2 phase per step from the BC14 energy budget (Ryan 12-04 ~05:50, option A).

Per step of results/stageG/d1203/selection.json: the beam's L2 phase that gives the live model's held L2 gain
(4165 MeV) with the BC14 energy feedback pair where it was, cos(phi) = (4165 - c_h cos(h) - c0) / c_PDES, from the
regression of the live model's L2 gain on the step records (results/stageG/d1203/l2_drift.json; h = the 14-4 / 14-5
half-difference). Assumes BC14's energy is held at 4165 MeV, the feedback has settled within the step, and the L2
amplitudes are the live model's. The configs keep everything else; L2_scan_vals_deg becomes
    phi(step) - median phi over the fitted steps + median (PDES + 45) over the fitted steps
so run_stageE_fit's L2 = l2_ref + gain x scan + block offset reads it unchanged, with the gain now a scale on the beam's
phase (prior centre 1) instead of on PDES. The PDES-based values stay in the config as L2_pdes_scan_vals_deg.

For a new block (tonight's re-anchor) the centring and the live-model regression must stay 12-03's, those of the fit:
--centre-from one of 12-03's energy-budget configs; each step's recorded AO922 is checked against the regression
(12-03: 21 MeV rms; a larger miss means the L2 station list or the live model changed: refit the regression).

  python scripts/stageG_d1203_eb_configs.py                                      (12-03: all blocks)
  python scripts/stageG_d1203_eb_configs.py --sel NEW/selection.json --rec RECORDS --out-dir NEW/machine_config_eb \
      --out-sel NEW/selection_eb.json --centre-from results/stageG/d1203/machine_config_eb/B00.json
-> results/stageG/d1203/machine_config_eb/B##.json, selection_eb.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REC = REPO.parent / "facet2-twobunch-rl-deploy/data/srv01/2026-12-03_S5"
D = REPO / "results/stageG/d1203"
E_L2_MEV = 4165.0


def med(d, group, key):
    v = ((d.get(group) or {}).get(key) or {}).get("median")
    return np.nan if v is None or v <= -9999 else float(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default=str(D / "selection.json"))
    ap.add_argument("--rec", default=str(REC))
    ap.add_argument("--out-dir", default=str(D / "machine_config_eb"))
    ap.add_argument("--out-sel", default=str(D / "selection_eb.json"))
    ap.add_argument("--centre-from", default=None, help="an energy-budget config whose centring and regression to keep")
    a = ap.parse_args()
    rec = Path(a.rec)
    if a.centre_from:
        cen = json.loads(Path(a.centre_from).read_text())["L2_eb_centre"]
        cf = cen["ao922_model"]
    else:
        cen, cf = None, json.loads((D / "l2_drift.json").read_text())["ao922_model"]
    sel = json.loads(Path(a.sel).read_text())
    phi, miss = {}, []
    for b in sel:
        for s in b["steps"]:
            d = json.loads((rec / f"{s['name']}.json").read_text())
            h = 0.5 * (med(d, "drift", "LI14:KLYS:41:PDES") - med(d, "drift", "LI14:KLYS:51:PDES"))
            c = (E_L2_MEV - cf["c_cos_h"] * np.cos(np.radians(h)) - cf["c0"]) / cf["c_cosPDES"]
            if not np.isfinite(c) or abs(c) > 1:
                raise SystemExit(f"{s['name']}: no energy-budget phase (h {h}, cos {c})")
            phi[s["name"]] = -float(np.degrees(np.arccos(c)))
            ao = med(d, "drift", "SIOC:SYS1:ML02:AO922")
            pred = cf["c_cosPDES"] * np.cos(np.radians(med(d, "phases", "LI12:SBST:1:PDES"))) + cf["c_cos_h"] * np.cos(np.radians(h)) + cf["c0"]
            miss.append(ao - pred)
    miss = np.asarray(miss)
    print(f"live-model L2 gain (AO922) against the regression: mean {np.nanmean(miss):+.0f}, rms {np.sqrt(np.nanmean(miss ** 2)):.0f} MeV "
          f"over {np.isfinite(miss).sum()} steps (12-03: rms 21)")
    if np.sqrt(np.nanmean(miss ** 2)) > 50:
        print("WARNING: the live model's L2 gain no longer follows 12-03's regression (station list or model changed): "
              "refit it before trusting the energy-budget phase")
    if cen is not None:
        m_phi, m_pdes = cen["median_phi_fitted_deg"], cen["median_pdes_plus45_fitted_deg"]
    else:
        fitted = [s for b in sel if not b["heldout"] for s in b["steps"]]
        m_phi = float(np.median([phi[s["name"]] for s in fitted]))
        m_pdes = float(np.median([s["L2_pdes"] + 45.0 for s in fitted]))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel_eb = []
    for b in sel:
        mc = json.loads(Path(b["machine_config"]).read_text())
        scan = [phi[s["name"]] - m_phi + m_pdes for s in b["steps"]]
        mc.update({"L2_pdes_scan_vals_deg": mc["L2_scan_vals_deg"], "L2_scan_vals_deg": scan,
                   "L2_eb_phase_deg": [phi[s["name"]] for s in b["steps"]], "L2_mode": "energy_budget",
                   "L2_eb_centre": {"median_phi_fitted_deg": m_phi, "median_pdes_plus45_fitted_deg": m_pdes,
                                    "ao922_model": cf}})
        p = out / f"{b['run']}.json"
        p.write_text(json.dumps(mc, indent=1))
        sel_eb.append({**b, "machine_config": str(p)})
        d_old = np.array(mc["L2_pdes_scan_vals_deg"])
        print(f"{b['run']}{' (held out)' if b['heldout'] else ''}: PDES scan {d_old.min():+.2f}..{d_old.max():+.2f}, "
              f"energy-budget scan {min(scan):+.2f}..{max(scan):+.2f} deg")
    Path(a.out_sel).write_text(json.dumps(sel_eb, indent=1))
    print(f"centring: phi {m_phi:.2f} deg -> PDES + 45 {m_pdes:+.2f} ({'kept from ' + a.centre_from if cen else 'this selection'}); "
          f"-> {a.out_sel}")


if __name__ == "__main__":
    main()
