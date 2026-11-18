"""Finite-difference gradient check of the new-frame surrogate against Bmad (Ryan 11-12: "after generation as a check
of a model we are relatively confident in"; 11-17: start it, base points and step as proposed). Builds one campaign:
six base points, and around each every one of the 35 surrogate inputs stepped down and up by 5 % of its training
range (clipped to the range), everything else held. Set-up as the stage-2 batches (Bmad 20261023, cavity feedback on
the design reference, single pass, 320 CSR bins, ISR fluctuations off).

  base points   3 E331 prior-state steps of one L2 scan (run 16034: steps at about 20 / 50 / 80 % of the scan;
                data/s2e_efb5_E331_prior), re-tracked here in the stage-2 row format (the 35 inputs and the fixed FF
                settings; BC14 / BC20 energy offsets 0, as in the processed table of that probe)
                3 held-out rows of the stage-2 batches a / b / c (one each; block "nested", measured-scan region, both
                bunches present; the row whose inputs sit furthest from the edges of the training range)
  rows          per base point: the base row + 35 x 2 stepped rows = 71; 426 in all. All rows of a base point share
                linac_id (same Tao seed). A linac / BC20 input step reuses the base point's injector beam; an injector
                input step needs its own Impact-T beam (6 x 13 x 2 = 156 new beams, 50k particles)

  PYTHONPATH=<twobunch-s2e-rl>/.worktrees/stageG_energyfb/src python scripts/stageG_gradcheck_make.py --name s2e_gradcheck_2026-11-17
-> data/<name>/{config.yaml, manifest.json, gradcheck.json, l0af_reference.json, beams/ (links to the cached beams of
   the E331 probe and the three batches)}; run with scripts/stageG_campaign_run_cleanenv.sh <name>
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

XG = Path(__file__).resolve().parents[1]
TB = XG.parent / "twobunch-s2e-rl"
E331 = XG / "data" / "s2e_efb5_E331_prior"
BATCHES = [TB / "data" / f"energyfb_stage2{b}_2026-11-12" for b in "abc"]
ALL = TB / "processed" / "energyfb_stage1_2abc_mfff_P4096_2026-11-14"
STEP = 0.05
E331_RUN, E331_FRACS = "16034", (0.2, 0.5, 0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=60)
    a = ap.parse_args()
    out = XG / "data" / a.name
    if out.exists():
        sys.exit(f"{out} exists")
    norm = json.loads(Path(str(ALL) + "_norm.json").read_text())
    keys, lo, hi = norm["knob_keys"], np.array(norm["knob_low"], float), np.array(norm["knob_high"], float)
    cfg = yaml.safe_load((BATCHES[2] / "config.yaml").read_text())
    template = json.loads((BATCHES[2] / "manifest.json").read_text())[0]
    ikeys, lkeys = list(template["injector"]), list(template["knobs"])           # 13 injector inputs; 7 fixed FF settings + 22 inputs
    assert sorted(k for k in ikeys + lkeys if k in keys) == sorted(keys)
    fixed = {k: template["knobs"][k] for k in lkeys if k not in keys}

    bases = []
    # E331 prior-state steps
    probe = json.loads((E331 / "probe.json").read_text())
    man = {r["idx"]: r for r in json.loads((E331 / "manifest.json").read_text())}
    steps = [r for r in probe["rows"] if r["run"] == E331_RUN]
    for f in E331_FRACS:
        r = steps[int(round(f * (len(steps) - 1)))]; m = man[r["idx"]]
        knobs = {**fixed, **{k: float(m["knobs"].get(k, 0.0)) for k in lkeys if k in keys}}
        assert all(k in m["knobs"] for k in lkeys if k in keys and k not in ("BC14EnergyOffset", "BC20EnergyOffset"))
        assert all(abs(m["knobs"][k] - v) < 1e-9 for k, v in fixed.items())
        bases.append({"name": f"e331_{E331_RUN}_step{r['step']}", "source": f"s2e_efb5_E331_prior idx {r['idx']} (run {E331_RUN}, step {r['step']}, scan {r['scan_deg']} deg)",
                      "injector": m["injector"], "knobs": knobs})
    # held-out rows of the stage-2 batches: the nested row in the measured-scan region furthest from the range edges
    with h5py.File(str(ALL) + ".h5") as h:
        camp = str(h.attrs["campaigns"]).split(","); ci, ri = h["campaign"][...], h["idx"][...]
        ok = h["drive_density"][...].astype(bool) & h["witness_density"][...].astype(bool) & h["holdout"][...].astype(bool)
        u = (h["knobs"][...] - lo) / (hi - lo)
    margin = np.minimum(u, 1 - u).min(1)
    for b in BATCHES:
        rows = {r["idx"]: r for r in json.loads((b / "manifest.json").read_text())}
        cand = [i for i in np.flatnonzero(ok & (ci == camp.index(b.name))) if rows[int(ri[i])]["block"] == "nested" and rows[int(ri[i])]["linac_region"] == "measured_scans"]
        i = max(cand, key=lambda j: margin[j]); m = rows[int(ri[i])]
        bases.append({"name": f"heldout_{b.name.split('_')[1]}_{m['idx']}", "source": f"{b.name} idx {m['idx']} (held-out injector point {m['injector_point']}; smallest edge margin {margin[i]:.3f})",
                      "injector": m["injector"], "knobs": dict(m["knobs"])})

    rows = []
    for bi, b in enumerate(bases):
        x0 = {**b["injector"], **b["knobs"]}

        def add(delta_key, sign, value):
            inj, kn = dict(b["injector"]), dict(b["knobs"])
            if delta_key is not None:
                (inj if delta_key in inj else kn)[delta_key] = value
            tag = b["name"] if delta_key is None or delta_key in kn else f"{b['name']}_{ikeys.index(delta_key)}{'m' if sign < 0 else 'p'}"
            rows.append({"idx": len(rows), "block": "jacobian", "beam": "impact", "injector_point": tag, "injector": inj, "knobs": kn, "linac_id": 1_000_000 + bi,
                         "linac_region": "gradcheck", "injector_region": "gradcheck", "holdout": True, "base": b["name"],
                         "jacobian_delta": "centre" if delta_key is None else f"{delta_key}{'-' if sign < 0 else '+'}", "delta_key": delta_key, "delta_sign": sign})
        add(None, 0, None)
        for j, k in enumerate(keys):
            for sign in (-1, +1):
                add(k, sign, float(np.clip(x0[k] + sign * STEP * (hi[j] - lo[j]), lo[j], hi[j])))

    cfg.update({"name": a.name, "output_dir": str(out), "n_workers": a.workers})
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(
        "# stageG_gradcheck_make.py (xtcav-gpsr-tuning): finite-difference gradient check of the new-frame surrogate; set-up as the\n"
        "# stage-2 batches (cavity feedback on the design reference, single pass, ISR fluctuations off, 320 CSR bins); hand-written\n"
        "# manifest (six base points, each input stepped -/+ 5 % of its range); run on the clean env (scripts/stageG_campaign_run_cleanenv.sh)\n" + yaml.safe_dump(cfg, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "gradcheck.json").write_text(json.dumps({"step_frac_of_range": STEP, "knob_keys": keys, "knob_low": lo.tolist(), "knob_high": hi.tolist(), "bases": bases}, indent=1))
    (out / "l0af_reference.json").write_text((BATCHES[2] / "l0af_reference.json").read_text())
    (out / "beams").mkdir()
    n_link = 0
    for src in [E331] + BATCHES:
        for d in sorted((src / "beams").iterdir()):
            if d.is_dir() and not (out / "beams" / d.name).exists():
                (out / "beams" / d.name).symlink_to(d.resolve(), target_is_directory=True); n_link += 1
    print(f"{out}: {len(bases)} base points, {len(rows)} rows, {len({json.dumps(r['injector'], sort_keys=True) for r in rows})} injector points, {n_link} cached beams linked, {a.workers} workers")
    for b in bases:
        print(f"  {b['name']:28s} L1 {b['knobs']['L1PhaseSet']:7.2f}  L2 {b['knobs']['L2PhaseSet']:7.2f}  {b['source']}")


if __name__ == "__main__":
    main()
