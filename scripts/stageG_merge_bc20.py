"""Stage G: merge the re-referenced, re-centred MFFF pool with the preprocessed BC20 block (same 37-knob frame) into one
training table, plus its truth table and an explicit role map (Ryan 11-05: fine-tune the early MFFF model on the block).

Roles: pool rows keep the split the early MFFF model trained with (the original role map; the rest is recomputed
identically by the DataModule);
each block row takes its Stage F base row's role (the block is crossed with Stage F's injector beams, so a block row
must not train on an injector point Stage F validates on). Group ids and pair keys of the block are offset past the
pool's so no split group or pair spans the two sources. The norm is the pool's (frame identical, checked; scaler =
the warm-start checkpoint's).

  python scripts/stageG_merge_bc20.py --pool <pool>.h5 --block <block>.h5 --block-manifest <manifest.json> \
      --early-role-map <ftc_s0 role map> --out <merged>.h5
-> <merged>.h5, <merged>_norm.json, <merged>_truth.h5, <merged>_roles.json
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from twobunch_cnf.dataset import TwoBunchFlowDataModule

OFFSET_KEYS = ("group", "pair_key")


def roles_of(table, role_map):
    dm = TwoBunchFlowDataModule(processed_h5=str(table), batch_size=64, num_workers=0, split="group",
                                orig_split=json.loads(Path(role_map).read_text())["roles"])
    dm.setup()
    keys = dm.full.row_keys
    out = {keys[i]: "train" for i in dm.train.indices}
    out.update({keys[i]: "val" for i in dm.val.indices})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--block-manifest", required=True)
    ap.add_argument("--early-role-map", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool, block, out = Path(a.pool), Path(a.block), Path(a.out)
    pn = json.loads(pool.with_name(pool.stem + "_norm.json").read_text())
    bn = json.loads(block.with_name(block.stem + "_norm.json").read_text())
    assert pn["knob_keys"] == bn["knob_keys"] and np.allclose(pn["knob_low"], bn["knob_low"]) \
        and np.allclose(pn["knob_high"], bn["knob_high"]), "pool and block knob frames differ"
    assert pn["treaty_point"] == bn["treaty_point"] == "MFFF"

    with h5py.File(pool, "r") as f, h5py.File(block, "r") as b, h5py.File(out.with_suffix(".tmp.h5"), "w") as g:
        camps = str(f.attrs["campaigns"]).split(",") + str(b.attrs["campaigns"]).split(",")
        for k, v in f.attrs.items():
            g.attrs[k] = v
        g.attrs["campaigns"] = ",".join(camps)
        merged = f"{pool} + {block} (stageG_merge_bc20.py)"
        g.attrs["merged"] = merged
        n_camp = len(str(f.attrs["campaigns"]).split(","))
        assert str(f.attrs.get("block_codes")) == str(b.attrs.get("block_codes")), "block codes differ"
        for name in f:
            if name not in b:
                raise KeyError(f"{name} missing from the block table")
            x, y = f[name][...], b[name][...]
            if name == "campaign":
                y = y + n_camp
            elif name in OFFSET_KEYS:
                y = np.where(y >= 0, y + int(x.max()) + 1, y)
            g.create_dataset(name, data=np.concatenate([x, y]))
        n_pool, n_block = f["knobs"].shape[0], b["knobs"].shape[0]
    out.with_suffix(".tmp.h5").rename(out)
    out.with_name(out.stem + "_norm.json").write_text(json.dumps({**pn, "n_records": n_pool + n_block,
                                                                  "merged": merged}, indent=2))
    with h5py.File(pool.with_name(pool.stem + "_truth.h5"), "r") as t, \
            h5py.File(block.with_name(block.stem + "_truth.h5"), "r") as u, \
            h5py.File(out.with_name(out.stem + "_truth.h5"), "w") as v:
        for name in t:
            v.create_dataset(name, data=np.concatenate([t[name][...], u[name][...]]))
        v.attrs["source"] = f"{pool.stem}_truth + {block.stem}_truth"

    early = roles_of(pool, a.early_role_map)          # every pool row's role in the early model's split
    # the map keeps the original entries only: the DataModule recomputes the other pool rows exactly as the early
    # run did (same campaigns, groups, seeds); pinning them all would trip its group check on the few groups the
    # per-campaign split already lets span two campaigns
    roles = dict(json.loads(Path(a.early_role_map).read_text())["roles"])
    man = {r["idx"]: r for r in json.loads(Path(a.block_manifest).read_text())}
    with h5py.File(block, "r") as b:
        bidx = b["idx"][...]
        bcamp = str(b.attrs["campaigns"]).split(",")[0]
    n_miss = 0
    for i in bidx:
        base = f"stageF_2026-11-04/{man[int(i)]['stageF_base_idx']}"
        if base not in early:
            n_miss += 1
            continue
        roles[f"{bcamp}/{int(i)}"] = early[base]
    rp = out.with_name(out.stem + "_roles.json")
    rp.write_text(json.dumps({"source": f"early MFFF split ({a.early_role_map}) + block rows = their Stage F base row's role",
                              "roles": roles}, indent=0))
    nb = {r: sum(1 for k, v in roles.items() if k.startswith(bcamp) and v == r) for r in ("train", "val")}
    print(f"-> {out}: {n_pool} pool + {n_block} block rows; block roles {nb}, {n_miss} without a base role (fresh split); {rp}")


if __name__ == "__main__":
    main()
