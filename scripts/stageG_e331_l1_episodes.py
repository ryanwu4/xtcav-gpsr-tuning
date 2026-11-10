"""E331 BC11 BLEN episodes (Ryan 11-09: model each constant-BLEN episode as one fitted L1 setpoint near nominal).

Per run: start time, BC11 BLEN level, L1 readback (KLYS_LI11_11/21 FB_FAST_PACT: first step, median, walk), charge at
the injector (TORO_IN10_791) and after BC11 (TORO_LI11_360), and the per-run L1 of the E331 fits (fitted L1 minus
the session offset). Runs are grouped into episodes by BLEN level (consecutive runs within 1 %).

  python scripts/stageG_e331_l1_episodes.py   -> results/stageG/identifiability/e331_l1_episodes.{json,txt}
"""
import json
import re
from pathlib import Path

import numpy as np
import scipy.io as sio

XG = Path(__file__).resolve().parents[1]
DAQ = Path("/home/rwu4/photoinjector-rl/XTCAV_analysis")
OUT = XG / "results/stageG/identifiability"
FITS = ("E331_G_scratch_vb10", "E331_G_scratch_sub10", "E331_G_scratch_sub05", "E331_G_scratch_sub02")
NOMINAL = [-19, -18, -20, -21, -19]  # logbook L1 settings of the five episodes, in time order


def run_table():
    rows = []
    for ds in sorted(p.name for p in DAQ.glob("E331_*")):
        d = sio.loadmat(str(DAQ / ds / f"{ds}.mat"), simplify_cells=True)["data_struct"]
        sc = d["scalars"]
        st = np.asarray(sc["steps"], int)
        if not len(st):
            continue
        t = [float(x) for x in re.findall(r"[\d.]+(?:e[+-]?\d+)?", str(d["save_info"]["local_time"]))]
        r = sc["BSA_List_S11RF"]
        l1 = np.nanmean([np.asarray(r[f"KLYS_LI11_{k}_FB_FAST_PACT"], float) for k in (11, 21)], 0)
        l1s = np.array([np.nanmedian(l1[st == s]) for s in np.unique(st)])
        med = lambda g, pv: float(np.nanmedian(np.asarray(sc[g][pv], float)))  # noqa: E731
        rows.append({"run": ds.split("_")[1], "clock_h": t[3] + t[4] / 60 + t[5] / 3600,
                     "l1_first": float(l1s[0]), "l1_med": float(np.nanmedian(l1s)), "l1_walk": float(np.ptp(l1s)),
                     "blen": med("BSA_List_S11", "BLEN_LI11_359_BRAW"),
                     "q_inj_nC": med("BSA_List_S10", "TORO_IN10_791_TMIT") * 1.602e-10,
                     "q_bc11_nC": med("BSA_List_S11", "TORO_LI11_360_TMIT") * 1.602e-10})
    return rows


def main():
    rows = run_table()
    ep, last = 0, None
    for r in rows:
        if last is not None and abs(r["blen"] / last - 1) > 0.01:
            ep += 1
        r["episode"], r["nominal"], last = ep + 1, NOMINAL[ep], r["blen"]
    for tag in FITS:
        f = XG / "results/stageE/fits" / f"{tag}.json"
        if not f.exists():
            continue
        pr = json.loads(f.read_text())["fits"][0]["per_run"]
        for r in rows:
            v = pr.get(f"E331/{r['run']}")
            if v:
                r[f"fit_{tag}"] = v["l1_deg"] - v["l1_session_deg"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e331_l1_episodes.json").write_text(json.dumps(rows, indent=1))
    lines = ["run   time   ep nominal  PACT first  PACT med  walk |  BLEN  | Q inj  Q BC11 nC | fitted L1 - session: "
             + " ".join(t.replace("E331_G_scratch_", "") for t in FITS)]
    for r in rows:
        h = r["clock_h"]
        fits = " ".join(f"{r[k]:6.2f}" if (k := f'fit_{t}') in r else "     -" for t in FITS)
        lines.append(f"{r['run']} {int(h):02d}:{int(60 * (h % 1)):02d}  E{r['episode']} {r['nominal']:5d}  {r['l1_first']:9.2f} "
                     f"{r['l1_med']:9.2f} {r['l1_walk']:5.2f} | {r['blen']:6.0f} | {r['q_inj_nC']:5.3f} {r['q_bc11_nC']:6.3f}  | {fits}")
    (OUT / "e331_l1_episodes.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
