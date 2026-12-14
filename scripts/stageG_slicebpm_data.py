"""Read a pySliceBPM file (Yiheng's slice BPM tool, schema 2) and summarise it for the December slice-BPM test
(Ryan 12-03). File layout (checked on pySliceBPM_00002_cont_2026-12-03-105753.h5):
  raw/bpm/{X,Y,TMIT}_{2445,3156,3218}   per shot; X, Y in mm
  analyzed/energy   GeV = E0_GeV + E_SLOPE_GeV_mm * X_2445 (BPM 2445, the energy BPM in BC20)
  analyzed/charge   nC = TMIT_2445 x e
  analyzed/{x1,y1}, {x2,y2}   = raw 3156, 3218 (mm)
  analyzed/{x,xp,y,yp}        at z_target: angle from transport_matrix (3156 -> 3218, x and y blocks, m / rad),
                              position drifted from 3156 (um, urad)
  analyzed/jaw_left, jaw_right   jaw edges (mm); config/jaw_offset = gap
Per quantity: fit u = c0 + c1 d + c2 d^2 over d = E / E0 - 1 (dispersion c1 in mm per unit d), robust and plain
spread of the residuals (per-shot noise, incl. slice orbit jitter), and the drive - witness offset (means on either
side of an energy cut; the witness is the low-energy, charge-dense end).

  python scripts/stageG_slicebpm_data.py FILE.h5 [--cut-GeV 9.93] [--fig out.png]
"""
import argparse
import json

import h5py
import numpy as np

Q = ["x1", "x2", "y1", "y2", "x", "xp", "y", "yp"]
UNIT = {"x1": 1e3, "x2": 1e3, "y1": 1e3, "y2": 1e3, "x": 1.0, "xp": 1.0, "y": 1.0, "yp": 1.0}   # -> um / urad


def load(path):
    with h5py.File(path, "r") as f:
        a = {k: f["analyzed"][k][()] for k in f["analyzed"]}
        meta = {**{k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items() if k != "bpm_pvs"},
                "config": {k: (v.item() if hasattr(v, "item") else v) for k, v in f["config"].attrs.items()},
                "machine_state": {k: (v.item() if hasattr(v, "item") else v) for k, v in f["machine_state"].attrs.items()},
                "transport_matrix": f["transport_matrix"][()].tolist()}
    return a, meta


def summarise(a, meta, cut):
    E0 = float(meta["E0_GeV"])
    d = a["energy"] / E0 - 1.0
    ok = np.isfinite(d) & np.isfinite(a["x1"])
    out = {"n_shots": int(ok.sum()), "energy_GeV": [float(a["energy"][ok].min()), float(a["energy"][ok].max())],
           "charge_nC": [float(a["charge"][ok].min()), float(a["charge"][ok].max())], "cut_GeV": cut, "q": {}}
    wit = ok & (a["energy"] < cut)
    drv = ok & (a["energy"] >= cut)
    for k in Q:
        u = a[k] * UNIT[k]
        c = np.polyfit(d[ok], u[ok], 2)
        res = u[ok] - np.polyval(c, d[ok])
        out["q"][k] = {"eta_mm": c[1] * 1e-3, "t2_um_at_1pct": c[0] * 1e-4, "c0": c[2],
                       "noise_robust": 1.4826 * float(np.median(np.abs(res - np.median(res)))),
                       "noise_std": float(res.std(ddof=3)),
                       "drive_minus_witness": float(u[drv].mean() - u[wit].mean()),
                       "dw_sem": float(np.hypot(u[drv].std(ddof=1) / np.sqrt(drv.sum()), u[wit].std(ddof=1) / np.sqrt(wit.sum())))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--cut-GeV", type=float, default=9.93)
    ap.add_argument("--fig", default=None)
    a_ = ap.parse_args()
    a, meta = load(a_.file)
    s = summarise(a, meta, a_.cut_GeV)
    print(json.dumps({k: meta[k] for k in ("timestamp", "scan_type")} | {"config": meta["config"]}, default=str))
    print(f"{s['n_shots']} shots, {s['energy_GeV'][0]:.3f}-{s['energy_GeV'][1]:.3f} GeV, charge {s['charge_nC'][0]:.3f}-"
          f"{s['charge_nC'][1]:.3f} nC, cut {s['cut_GeV']} GeV")
    print(f"{'':4s} {'eta (mm)':>9s} {'2nd @1%':>8s} {'noise rob':>9s} {'noise std':>9s} {'drive-wit':>10s} {'+-':>6s}   (um / urad)")
    for k, v in s["q"].items():
        print(f"{k:4s} {v['eta_mm']:9.2f} {v['t2_um_at_1pct']:8.1f} {v['noise_robust']:9.1f} {v['noise_std']:9.1f} "
              f"{v['drive_minus_witness']:10.1f} {v['dw_sem']:6.1f}")
    if a_.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
        E = a["energy"]
        for axi, k in zip(ax.flat, ["x1", "x2", "charge", "y1", "y2", "x"]):
            u = a[k] * (UNIT.get(k, 1.0))
            axi.scatter(E, u, s=10, c=a["jaw_left"], cmap="viridis")
            if k in s["q"]:
                dd = np.linspace(np.nanmin(E), np.nanmax(E), 100) / float(meta["E0_GeV"]) - 1
                q = s["q"][k]
                axi.plot(dd * float(meta["E0_GeV"]) + float(meta["E0_GeV"]),
                         q["c0"] + q["eta_mm"] * 1e3 * dd + q["t2_um_at_1pct"] * 1e4 * dd ** 2, "k-", lw=1)
            axi.axvline(a_.cut_GeV, color="r", lw=0.8, ls="--")
            axi.set_xlabel("slice energy (GeV, BPM 2445)")
            axi.set_ylabel({"charge": "charge (nC)", "x": "x at z_target (um)"}.get(k, f"{k} (um)"))
        fig.suptitle(f"{a_.file.split('/')[-1]}  (colour: jaw position)")
        fig.savefig(a_.fig, dpi=110)
        print(a_.fig)


if __name__ == "__main__":
    main()
