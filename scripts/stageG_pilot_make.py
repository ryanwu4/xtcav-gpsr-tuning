"""Pilot for the new training-box centre (Ryan 11-10, docs/stageG_log.md): the corrected tracking (energy feedback on
the design reference, no L1XF wake, Bmad 20261023, single pass) over L1 phase, L2 phase and the drive-witness laser
delay, for an E331-like (2.15 nC) and an E300-like (1.6 nC) injector. Everything else at the E331 prior state
(S20 magnets at the 04-15 readbacks), except: BC20 movers 0, L0B phase -13 deg (DAQ readback), energy setpoints 0.

  python scripts/stageG_pilot_make.py [--name s2e_pilot_2026-11-10] [--points 30] [--workers 60]
-> data/<name>/{config.yaml, manifest.json, pilot.json, l0af_reference.json, beams/}; run with
   scripts/stageG_probe_run_bmad20261023.sh <name>

Rows: per injector point (2 presets x 5 delays) `points` Latin-hypercube (L1, L2) pairs, a different draw per delay
and the same draw for both presets (paired); plus one slice (E331-like, 8.8 ps) repeated with the S2E golden
sextupole strengths. Delays reuse the cached Impact-T beams where they exist (7.9 / 8.8 / 10.3 ps for E331).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

XG = Path(__file__).resolve().parents[1]
DATA = XG / "data"
SRC = "s2e_efb4_E331_prior"                       # config, E331 prior knobs, injector template, beam cache
L1, L2 = (-27.0, -16.5), (-52.0, -26.0)
MOVERS = [f"S{a}E{b}_{c}Offset" for a, b in (("1", "L"), ("2", "L"), ("2", "R"), ("1", "R")) for c in "xy"]
GOLDEN_SEXT = {"S1ELkG": 2089.4846449653, "S2ELkG": -3954.374460403, "S3ELkG": -1087.9568814486}
GOLDEN_SEXT.update({k.replace("EL", "ER"): v for k, v in list(GOLDEN_SEXT.items())})
DELAY = "distgen:t_dist:dists:d2:avg_t:value"
PRESETS = {     # delays [ps]; the E331 ones at 7.9 / 8.8 / 10.3 are the cached beams' exact values
    "E331like": {"delays": (6.5, 7.899999976158142, 8.799999937415123, 10.299999982118607, 12.0), "over": {}},
    "E300like": {"delays": (6.5, 7.9, 9.0, 10.3, 12.0),
                 "over": {"distgen:total_charge:value": 1600.0, "distgen:t_dist:dists:d1:sigma_t:value": 1.17,
                          "distgen:t_dist:dists:d2:sigma_t:value": 1.17}},
}


def lhs(n, rng):
    u = (rng.permuted(np.tile(np.arange(n), (2, 1)), axis=1).T + rng.random((n, 2))) / n
    return np.column_stack([L1[0] + u[:, 0] * (L1[1] - L1[0]), L2[0] + u[:, 1] * (L2[1] - L2[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="s2e_pilot_2026-11-10")
    ap.add_argument("--points", type=int, default=30)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261110)
    a = ap.parse_args()
    src, dst = DATA / SRC, DATA / a.name
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    man = json.loads((src / "manifest.json").read_text())
    base_knobs = dict(man[0]["knobs"])
    inj0 = dict(next(r["injector"] for r in man if abs(r["injector"][DELAY] - 8.8) < 1e-3))
    base_knobs.update({k: 0.0 for k in MOVERS})
    base_knobs.update({"L0BPhaseSet": -13.0, "L0BEnergyOffset": 0.0, "L1EnergyOffset": 0.0, "L2EnergyOffset": 0.0,
                       "L3EnergyOffset": 0.0, "BC14EnergyOffset": 0.0, "BC20EnergyOffset": 0.0})
    rng = np.random.default_rng(a.seed)
    draws = [lhs(a.points, rng) for _ in range(5)]
    rows, meta = [], []

    def add(preset, i_delay, delay, knob_over, tag):
        inj = {**inj0, **PRESETS[preset]["over"], DELAY: float(delay)}
        for j, (l1, l2) in enumerate(draws[i_delay]):
            idx = len(rows)
            rows.append({"idx": idx, "block": "pilot", "beam": "impact", "injector_point": f"{preset}_d{i_delay}",
                         "injector": inj, "knobs": {**base_knobs, **knob_over, "L1PhaseSet": float(l1), "L2PhaseSet": float(l2)},
                         "linac_id": j, "linac_region": "pilot", "injector_region": "pilot", "holdout": False})
            meta.append({"idx": idx, "preset": preset, "delay_ps": float(delay), "sextupoles": tag, "point": j,
                         "L1PhaseSet": float(l1), "L2PhaseSet": float(l2)})

    for preset, p in PRESETS.items():
        for i, d in enumerate(p["delays"]):
            add(preset, i, d, {}, "readback")
    add("E331like", 2, PRESETS["E331like"]["delays"][2], GOLDEN_SEXT, "golden")

    cfg = yaml.safe_load((src / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(dst), "n_workers": a.workers, "energy_feedback": "cavity",
                "energy_feedback_split": False, "radiation_fluctuations": False})
    dst.mkdir(parents=True)
    (dst / "config.yaml").write_text(
        "# stageG_pilot_make.py: pilot for the new training-box centre; cavity feedback on the design reference, single\n"
        "# pass, ISR fluctuations off; run on Bmad 20261023 with scripts/stageG_probe_run_bmad20261023.sh\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    (dst / "manifest.json").write_text(json.dumps(rows, indent=1))
    (dst / "pilot.json").write_text(json.dumps({"L1": L1, "L2": L2, "presets": PRESETS, "base_knobs": base_knobs,
                                                 "golden_sextupoles": GOLDEN_SEXT, "seed": a.seed, "rows": meta}, indent=1))
    shutil.copy(src / "l0af_reference.json", dst / "l0af_reference.json")
    shutil.copytree(src / "beams", dst / "beams")
    n_inj = len({json.dumps(r["injector"], sort_keys=True) for r in rows})
    print(f"{dst}: {len(rows)} rows, {n_inj} injector points, {a.workers} workers")


if __name__ == "__main__":
    main()
