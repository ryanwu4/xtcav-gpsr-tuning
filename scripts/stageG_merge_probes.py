"""Stage G retraining (Ryan 11-09): append preprocessed Bmad probe rows (stageF_make_bmad_probe.py campaigns, MFFF
beams) to the from-scratch MFFF model's training table, for a warm-started fine-tune of c_g_scratch_ema.

Same steps as stageG_merge_bc20.py (datasets concatenated; campaign ids offset past the base table's; group ids and
pair keys offset where >= 0; truth tables concatenated), except:
  - norm: the base table's (the "...s" table: the MFFF scaler c_g_scratch trained with; a warm start takes the
    checkpoint's scaler anyway), n_records updated
  - roles: the base table's role map unchanged (old rows get exactly c_g_scratch's train / val split), every probe
    row pinned to "train" (each probe has only 3 injector beams, so a group split would put up to half a probe in
    validation, and the reset points of two probes share their beams), except the held-out points: role "test" and
    holdout = True (in neither split, no pair source). The known-answer states stay out of training this way: the
    truth-B probe is not preprocessed at all, the BC20 fit's fitted point (truth A) is held out here.

  python scripts/stageG_merge_probes.py --base processed/xtcav24g_mfff_bc20_P4096_2026-11-06s.h5 \
      --base-roles processed/xtcav24g_mfff_bc20_P4096_2026-11-06_roles.json --probes processed/probes_mfff_P4096_<D>.h5 \
      --hold s2e_probe_E331_gb:gb --out processed/xtcav24g_mfff_bc20_probes_P4096_<D>.h5
-> <out>.h5, <out>_norm.json, <out>_truth.h5, <out>_roles.json
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

XG = Path(__file__).resolve().parents[1]
OFFSET_KEYS = ("group", "pair_key")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-roles", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--hold", nargs="*", default=[], metavar="CAMPAIGN:POINT", help="probe points kept out of training")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, pr, out = Path(a.base), Path(a.probes), Path(a.out)
    bn = json.loads(base.with_name(base.stem + "_norm.json").read_text())
    pn = json.loads(pr.with_name(pr.stem + "_norm.json").read_text())
    assert bn["knob_keys"] == pn["knob_keys"] and np.allclose(bn["knob_low"], pn["knob_low"]) \
        and np.allclose(bn["knob_high"], pn["knob_high"]), "base and probe knob frames differ"
    assert bn["treaty_point"] == pn["treaty_point"] == "MFFF"
    hold = {}
    for h in a.hold:
        c, p = h.split(":")
        hold.setdefault(c, set()).add(p)

    with h5py.File(base, "r") as f, h5py.File(pr, "r") as b:
        bcamps, pcamps = str(f.attrs["campaigns"]).split(","), str(b.attrs["campaigns"]).split(",")
        assert not set(bcamps) & set(pcamps), "a probe campaign is already in the base table"
        assert str(f.attrs.get("block_codes")) == str(b.attrs.get("block_codes")), "block codes differ"
        assert set(hold) <= set(pcamps), f"held-out campaigns not in the probe table: {set(hold) - set(pcamps)}"
        pc, pidx = b["campaign"][...], b["idx"][...]
        point = {c: {r["idx"]: r["point"] for r in json.loads((XG / "data" / c / "probe.json").read_text())["rows"]}
                 for c in pcamps}
        keys = [f"{pcamps[int(c)]}/{int(i)}" for c, i in zip(pc, pidx)]
        held = np.array([point[pcamps[int(c)]][int(i)] in hold.get(pcamps[int(c)], ()) for c, i in zip(pc, pidx)])
        merged = f"{base} + {pr} (stageG_merge_probes.py)"
        with h5py.File(out.with_suffix(".tmp.h5"), "w") as g:
            for k, v in f.attrs.items():
                g.attrs[k] = v
            g.attrs["campaigns"] = ",".join(bcamps + pcamps)
            g.attrs["merged"] = merged
            for name in f:
                if name not in b:
                    raise KeyError(f"{name} missing from the probe table")
                x, y = f[name][...], b[name][...]
                if name == "campaign":
                    y = y + len(bcamps)
                elif name in OFFSET_KEYS:
                    y = np.where(y >= 0, y + int(x.max()) + 1, y)
                elif name == "holdout":
                    y = y | held
                g.create_dataset(name, data=np.concatenate([x, y]))
            assert "holdout" in f or not held.any(), "no holdout dataset to mark the held-out points"
        n_base, n_pr = f["knobs"].shape[0], b["knobs"].shape[0]
    out.with_suffix(".tmp.h5").rename(out)
    out.with_name(out.stem + "_norm.json").write_text(json.dumps({**bn, "n_records": n_base + n_pr, "merged": merged},
                                                                 indent=2))
    bt, pt = base.with_name(base.stem + "_truth.h5"), pr.with_name(pr.stem + "_truth.h5")
    with h5py.File(bt, "r") as t, h5py.File(pt, "r") as u, h5py.File(out.with_name(out.stem + "_truth.h5"), "w") as v:
        assert set(t) == set(u), "truth tables have different datasets"
        for name in t:
            v.create_dataset(name, data=np.concatenate([t[name][...], u[name][...]]))
        v.attrs["source"] = f"{bt.name} + {pt.name}"
    rm = json.loads(Path(a.base_roles).read_text())
    roles = dict(rm["roles"])
    for k, h in zip(keys, held):
        roles[k] = "test" if h else "train"
    rp = out.with_name(out.stem + "_roles.json")
    rp.write_text(json.dumps({"source": f"{a.base_roles} (base rows) + probe rows pinned to train, held-out points "
                                        f"{sorted(a.hold)} as test (stageG_merge_probes.py)", "roles": roles}, indent=0))
    per = {c: (int(((pc == j) & ~held).sum()), int(((pc == j) & held).sum())) for j, c in enumerate(pcamps)}
    print(f"-> {out}: {n_base} base + {n_pr} probe rows; per probe (train, held out): {per}; {rp}")


if __name__ == "__main__":
    main()
