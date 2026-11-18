"""Along-the-machine table of a Bmad probe: per treaty point, the drive-witness spacing, the energy difference between
the bunches and each bunch's rms length, from the per-row statistics the campaign saves (sample_*.json "specs").
Medians over the probe's rows, all runs or one run, optionally the first / last third of each run's window.

  python scripts/stageG_efb_probe_chain.py s2e_efb_probe_E331_newpriors_L1m3 [--run 16023] [--point fit]
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
POINTS = ("ENDDL10", "BC11CBEG", "BL11356", "ENDL2F", "BL14888", "ENDL3F_2", "BEGBC20", "XTCAVF")
NOTE = {"ENDDL10": "injector exit", "BC11CBEG": "before BC11", "BL11356": "after BC11", "ENDL2F": "end of L2",
        "BL14888": "after BC14", "ENDL3F_2": "end of L3", "BEGBC20": "before BC20", "XTCAVF": "at the TCAV"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--run", default=None)
    ap.add_argument("--point", default=None)
    a = ap.parse_args()
    d = REPO / "data" / a.probe
    rows = [r for r in json.loads((d / "probe.json").read_text())["rows"]
            if (a.run is None or r["run"] == a.run) and (a.point is None or r["point"] == a.point)]
    tab = {p: [] for p in POINTS}
    for r in rows:
        f = d / f"sample_{r['idx']:05d}.json"
        if not f.exists():
            continue
        sp = json.loads(f.read_text()).get("specs", {})
        for p in POINTS:
            s = sp.get(p)
            if not s or "PDrive_median_energy" not in s:
                continue
            tab[p].append([1e6 * s["bunchSpacing"], 1e-6 * (s["PDrive_median_energy"] - s["PWitness_median_energy"]),
                           1e6 * s["sigma_z_rms_drive"], 1e6 * s["sigma_z_rms_witness"], 1e-9 * s["mean_energy_eV"],
                           1e-6 * s["PDrive_sigmaSI90_energy"], 1e-6 * s["PWitness_sigmaSI90_energy"]])
    print(f"{a.probe}{' run ' + a.run if a.run else ''}: medians over {len(rows)} rows")
    print("point      where            spacing um   D-W energy MeV   drive sz um   witness sz um   E GeV   energy spread D / W MeV (90 % core)")
    for p in POINTS:
        if not tab[p]:
            continue
        m = np.median(np.array(tab[p]), axis=0)
        print(f"{p:10s} {NOTE[p]:15s} {m[0]:+9.0f}     {m[1]:+8.2f}        {m[2]:7.0f}       {m[3]:7.0f}       {m[4]:6.3f}   {m[5]:6.2f} / {m[6]:6.2f}")


if __name__ == "__main__":
    main()
