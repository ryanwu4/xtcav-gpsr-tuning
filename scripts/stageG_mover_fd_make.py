"""Bmad finite differences of the 8 sextupole-mover axes at one fitted state (Ryan 11-26: the Bmad check of the
surrogate's mover Jacobian and its linear range, scripts/stageG_mover_jacobian.py). One base row of a tracked probe,
re-tracked here, and every mover axis stepped by +-h for each h in --sizes-um, everything else held; all rows share
the base row's injector beam (cached in the probe) and linac_id, so a difference between two rows is the mover alone.
Set-up as the probe (Bmad 20261023, cavity feedback, 320 CSR bins, ISR fluctuations off, 50k particles).

  python scripts/stageG_mover_fd_make.py --probe s2e_efb_probe_E300_nolatent_norowcorr_r3 --run 15673 --step 8 \\
      --name s2e_moverfd_E300_2026-11-26 [--sizes-um 50 150 400 1000] [--workers 40]
-> data/<name>/{config.yaml, manifest.json, moverfd.json, l0af_reference.json, beams/ (links to the probe's beams)};
   run with scripts/stageG_campaign_run_cleanenv.sh <name>; score with scripts/stageG_mover_fd_score.py
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

XG = Path(__file__).resolve().parents[1]
MOVERS = ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset", "S2ER_yOffset",
          "S1ER_xOffset", "S1ER_yOffset"]
LINAC_ID = 3_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sizes-um", type=float, nargs="+", default=[50, 150, 400, 1000])
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    src, out = XG / "data" / a.probe, XG / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    probe = json.loads((src / "probe.json").read_text())
    man = {r["idx"]: r for r in json.loads((src / "manifest.json").read_text())}
    hit = [r for r in probe["rows"] if r["run"] == a.run and r["step"] == a.step]
    if len(hit) != 1:
        sys.exit(f"{len(hit)} probe rows for run {a.run} step {a.step}")
    base = man[hit[0]["idx"]]
    rows = []

    def add(key, h_um, sign):
        kn = dict(base["knobs"])
        if key is not None:
            kn[key] = float(base["knobs"][key]) + sign * h_um * 1e-6
        rows.append({**{k: v for k, v in base.items() if k not in ("idx", "knobs", "linac_id")}, "idx": len(rows),
                     "knobs": kn, "linac_id": LINAC_ID, "linac_region": "moverfd", "base": f"{a.probe} idx {base['idx']}",
                     "jacobian_delta": "centre" if key is None else f"{key}{'-' if sign < 0 else '+'}{h_um:g}um",
                     "delta_key": key, "delta_sign": sign, "delta_um": 0.0 if key is None else h_um})
    add(None, 0.0, 0)
    for k in MOVERS:
        for h in a.sizes_um:
            for s in (-1, +1):
                add(k, h, s)
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_mover_fd_make.py (xtcav-gpsr-tuning): Bmad finite differences of the 8 sextupole-mover axes at one\n"
        f"# fitted state ({a.probe}, run {a.run} step {a.step}); set-up as that probe; hand-written manifest; run on the\n"
        "# clean env (scripts/stageG_campaign_run_cleanenv.sh)\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "moverfd.json").write_text(json.dumps({"probe": a.probe, "probe_idx": base["idx"], "run": a.run, "step": a.step,
                                                  "movers": MOVERS, "sizes_um": a.sizes_um,
                                                  "base_movers_m": {k: base["knobs"][k] for k in MOVERS}}, indent=1))
    (out / "l0af_reference.json").write_text((src / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    for d in sorted((src / "beams").iterdir()):
        if d.is_dir():
            (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True)
    print(f"{out}: {len(rows)} rows (base = probe idx {base['idx']}, L1 {base['knobs']['L1PhaseSet']:.2f}, "
          f"L2 {base['knobs']['L2PhaseSet']:.2f}), sizes {a.sizes_um} um, {a.workers} workers")


if __name__ == "__main__":
    main()
