"""Stage G (Ryan 11-08: would un-normalized images carry more information?): per-step median DTOTR2 frame counts (deployed
preprocessing incl. the 35-count threshold; 15 on-shots per step) next to every BSA charge (TORO / BPMS TMIT) and BLEN
reading, with their step-to-step correlations. CPU only, reads the DAQ.
  python scripts/stageG_counts_by_step.py E331_16022
"""
import sys, json, numpy as np
sys.path.insert(0, "/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/src")
from xtcav_gpsr_tuning import targets_real as tr
for name in sys.argv[1:]:
    ds, cls, sps, a, refs = tr.load_dataset(name)
    lists = ds.scalarLists() if callable(getattr(ds, "scalarLists", None)) else ds.scalarLists
    pvs = {l: list(ds.PVsInList(l)) for l in lists if l.startswith("BSA")}
    pick = {l: [p for p in v if any(t in p for t in ("TORO", "BLEN", "TMIT"))] for l, v in pvs.items()}
    print(name, {l: v for l, v in pick.items() if v})
    sc = {}
    for l, v in pick.items():
        for p in v:
            try: sc[p] = np.asarray(ds.getScalar(l, p), float)
            except Exception: pass
    on = np.concatenate([np.asarray(cls["ix_plus"], int), np.asarray(cls["ix_neg"], int)])
    rng = np.random.default_rng(0)
    rows = []
    for st in np.unique(sps[on]):
        ix = on[sps[on] == st]; ix = rng.choice(ix, min(15, len(ix)), replace=False)
        c = np.array([tr.processed_frame(a, int(i), refs, int(st)).sum() for i in ix])
        rows.append((int(st), float(np.median(c)), {p: float(np.nanmedian(v[ix])) for p, v in sc.items()}, len(ix)))
    q = [k for k in sc if "IN10" in k and "TMIT" in k]
    print(f"{'step':>4} {'counts':>9} " + " ".join(f"{k[:22]:>22}" for k in sc))
    for st, c, s, n in rows:
        print(f"{st:4d} {c:9.3g} " + " ".join(f"{s[k]:22.4g}" for k in sc))
    c = np.array([r[1] for r in rows])
    for k in sc:
        v = np.array([r[2][k] for r in rows])
        if np.isfinite(v).sum() > 3 and np.nanstd(v) > 0:
            print(f"  corr(counts, {k}) {np.corrcoef(c[np.isfinite(v)], v[np.isfinite(v)])[0,1]:+.2f}")
    print(f"  counts: max/min over steps {c.max()/c.min():.2f}, std/mean {c.std()/c.mean():.2f}")
