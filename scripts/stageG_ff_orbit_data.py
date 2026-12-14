"""Final-focus orbit per fitted step (12-06, docs/stageG_twoday_orbit_plan.md): medians over the TCAV-off frames (step
npz tag "off") of x and y at BPMs 3156, 3218, 3265, 3315 and 2445, joined to the frames by pulse ID; per-day medians of
the FF magnet readbacks over the fitted steps. The TCAV-on frames are left out: the TCAV moves 3156 x by ~0.25 mm when
on, and the model references the TDC phase to the bunch mean (no centroid kick).
  python scripts/stageG_ff_orbit_data.py  -> results/stageG/ff_orbit/orbit_{1203,1204}.json"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRV = Path("/home/rwu4/photoinjector-rl/facet2-twobunch-rl-deploy/data/srv01")
DAYS = {"1203": ("2026-12-03", "results/stageG/d1203/selection_eb.json"),
        "1204": ("2026-12-04", "results/stageG/d1203/refit1204/selection_eb.json")}
BPMS = (3156, 3218, 3265, 3315, 2445)
MAGNETS = ("LI20:LGPS:3011:BACT", "LI20:LGPS:3311:BACT", "LI20:LGPS:3151:BACT", "LI20:XCOR:3026:BACT",
           "LI20:YCOR:3017:BACT", "LI20:YCOR:3057:BACT", "LI20:XCOR:3086:BACT")   # Q5FF Q4FF Q3FF XC1 YC1 YC2 XC3


def step_orbit(npz):
    z = np.load(npz)
    off = set(z["pulse_id"][z["tag"] == "off"].tolist())
    out = {"n_off": len(off)}
    for b in BPMS:
        for a in "XY":
            m = z["update_name"] == f"BPMS:LI20:{b}:{a}BR"
            pid, v = z["update_pulse_id"][m], z["update_value"][m]
            v = np.array([x for p, x in zip(pid, v) if p in off and np.isfinite(x) and x > -9000])
            if v.size:
                med = float(np.median(v))
                out[f"{a.lower()}{b}"] = med
                out[f"{a.lower()}{b}_err"] = float(1.4826 * np.median(np.abs(v - med)) / np.sqrt(v.size))
                out[f"{a.lower()}{b}_n"] = int(v.size)
    return out


def main():
    dest = REPO / "results/stageG/ff_orbit"
    dest.mkdir(parents=True, exist_ok=True)
    for tag, (day, sel) in DAYS.items():
        files = {f.stem: f for f in SRV.glob(f"{day}_*/step_*.json")}
        steps, mags = {}, {k: [] for k in MAGNETS}
        for b in json.loads((REPO / sel).read_text()):
            for s in b["steps"]:
                f = files.get(s["name"])
                if f is None:
                    print(f"  {day} {s['name']}: no step record")
                    continue
                steps[s["name"]] = {"run": b["run"], "heldout": b.get("heldout", False), **step_orbit(f.with_suffix(".npz"))}
                m = json.loads(f.read_text()).get("magnets", {})
                for k in MAGNETS:
                    if isinstance(m.get(k), (int, float)):
                        mags[k].append(float(m[k]))
        fitted = [v for v in steps.values() if not v["heldout"]]
        summ = {f"{a}{b}": float(np.median([v[f"{a}{b}"] for v in fitted if f"{a}{b}" in v])) for b in BPMS for a in "xy"}
        out = {"day": day, "selection": sel, "units": "mm (BPM readings), kG / kG.m (magnets)",
               "magnets_median": {k: float(np.median(v)) for k, v in mags.items() if v}, "orbit_median_fitted": summ,
               "steps": steps}
        (dest / f"orbit_{tag}.json").write_text(json.dumps(out, indent=1))
        print(f"{day}: {len(steps)} steps ({len(fitted)} fitted), off frames per step "
              f"{np.median([v['n_off'] for v in steps.values()]):.0f}; fitted-step medians (um): "
              + " ".join(f"{k} {v * 1e3:+.0f}" for k, v in summ.items()))
        print("   magnets: " + " ".join(f"{k.split(':')[1]}{k.split(':')[2]} {v:.4f}" for k, v in out["magnets_median"].items()))


if __name__ == "__main__":
    main()
