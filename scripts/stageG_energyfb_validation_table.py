"""Row-by-row comparison of feedback validation runs (same rows, different frames).
  python scripts/stageG_energyfb_validation_table.py s2e_efbval5_cavity s2e_efbval4_cavity [s2e_probe_E331_gs]
Prints, per row and run: the feedback record, mean energy vs target at the feedback points, transmission,
drive-witness spacing, sigma_z and Twiss mismatch where recorded."""
import json
import sys
from pathlib import Path

runs = sys.argv[1:]
rows = sorted(int(p.stem.split("_")[1]) for p in Path(f"data/{runs[0]}").glob("sample_*.json"))
PTS = ["PR10571", "ENDDL10", "BX0FBEG", "BC11CBEG", "BL11356", "ENDL2F", "BL14888", "ENDL3F_2", "BEGBC20", "S1EL#1", "S2EL#1", "IM2452", "MFFF", "XTCAVF", "PENT"]
for i in rows:
    print(f"== row {i}")
    for run in runs:
        f = Path(f"data/{run}/sample_{i:05d}.json")
        if not f.exists():
            print(f"  {run}: missing"); continue
        r = json.loads(f.read_text()); e = r.get("energy_feedback") or {}
        if e:
            ref = e.get("reference") or {}
            print(f"  {run}: scales " + " ".join(f"{s} {v['scale']:.4f}" for s, v in e["sections"].items())
                  + (f" | L0B offset {ref['L0BEnergyOffset_V'] / 1e6:+.3f} MV, P0C(BX0FBEG) {ref['p0c_BX0FBEG_eV'] / 1e6:.4f}" if ref else "")
                  + " | targets " + " ".join(f"{v / 1e6:.2f}" for v in e["targets_eV"].values()))
        else:
            print(f"  {run}: no feedback")
        for p in PTS:
            s = r["specs"].get(p)
            if not s:
                continue
            keys = {k: s[k] for k in s if isinstance(s[k], (int, float))}
            out = [f"T {keys.get('transmission_total', float('nan')):.4f}"]
            if "mean_energy_eV" in keys: out.append(f"E {keys['mean_energy_eV'] / 1e6:9.2f}")
            if "mean_x_m" in keys: out.append(f"x {1e3 * keys['mean_x_m']:+.3f} mm")
            for k in ("sigma_z_rms_drive", "sigma_z_rms_witness"):
                if k in keys: out.append(f"{k[12:]} sz {1e6 * keys[k]:6.1f}")
            for k in sorted(keys):
                if "BMAG" in k.upper() or "spacing" in k.lower() or "norm_emit" in k.lower():
                    out.append(f"{k} {keys[k]:.4g}")
            print(f"    {p:9s} " + " | ".join(out))
