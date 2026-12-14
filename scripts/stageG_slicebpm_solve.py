"""Mover move table for the December slice-BPM test (Ryan 12-03): the operator types the moves into the sextupole GUI.

Damped least squares on a measured miss r (measured - target, per quantity) with a response matrix J (per um of
mover, from the surrogate, stageG_slicebpm_model.py, or measured from the 0, +h, 0, -h steps):
    minimise sum_i ((r_i + (J du)_i) / sigma_i)^2   over the chosen axes du,
solved by a truncated SVD of the weighted J (directions with singular value < rcond x the largest are left alone),
then scaled by `gain` and clipped to +-trust um per axis. Targets: the reference measurement ("return") or zero
drive - witness offsets ("overlap"); the caller builds r.

Signs: the model's mover offset against the GUI setpoint is NOT settled (fit register). SIGN maps model -> GUI and
stays +1 until the first measured +-h pair settles it per axis.

  python scripts/stageG_slicebpm_solve.py --J results/stageG/slicebpm/model_v1.json --state E331_16021_37 \\
      --miss miss.json [--select slice align] [--axes S2EL_x S2ER_x ...] [--gain 0.7] [--trust-um 200]
  miss.json: {"quantity": value, ...} in the J file's units (um), measured - target; optional "sigma": {...}
"""
import argparse
import fnmatch
import json

import numpy as np

AXES = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]
GUI_PV = {"S1EL_x": "SIOC:SYS1:ML00:AO551", "S1EL_y": "SIOC:SYS1:ML00:AO556", "S2EL_x": "SIOC:SYS1:ML00:AO501",
          "S2EL_y": "SIOC:SYS1:ML00:AO506", "S2ER_x": "SIOC:SYS1:ML00:AO516", "S2ER_y": "SIOC:SYS1:ML00:AO521",
          "S1ER_x": "SIOC:SYS1:ML00:AO566", "S1ER_y": "SIOC:SYS1:ML00:AO571"}
SIGN = {a: +1 for a in AXES}          # model offset -> GUI setpoint; UNVERIFIED until the first measured pair


def solve(J, r, sigma, gain=0.7, trust_um=200.0, rcond=0.05):
    """du (um) for the columns of J; also the predicted miss after the step and the kept singular values."""
    A, b = J / sigma[:, None], r / sigma
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s >= rcond * s[0]
    du = -(Vt[keep].T @ ((U[:, keep].T @ b) / s[keep]))
    du = np.clip(gain * du, -trust_um, trust_um)
    return du, r + J @ du, s, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--J", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--which", default="J_central_per_um|200", help="J_autodiff_per_um or J_central_per_um|<h>")
    ap.add_argument("--miss", required=True)
    ap.add_argument("--select", nargs="+", default=["*slice*", "*align*"], help="quantity name patterns")
    ap.add_argument("--axes", nargs="+", default=AXES)
    ap.add_argument("--gain", type=float, default=0.7)
    ap.add_argument("--trust-um", type=float, default=200.0)
    ap.add_argument("--rcond", type=float, default=0.05)
    a = ap.parse_args()
    st = next(s for s in json.load(open(a.J))["states"] if s["state"] == a.state)
    keys = st["keys"]
    if a.which.startswith("J_central"):
        h = a.which.split("|")[1]
        Jf = np.array([st["J_central_per_um"][f"{mv}|{h}"] for mv in
                       ["S1EL_xOffset", "S1EL_yOffset", "S2EL_xOffset", "S2EL_yOffset", "S2ER_xOffset",
                        "S2ER_yOffset", "S1ER_xOffset", "S1ER_yOffset"]]).T
    else:
        Jf = np.array(st["J_autodiff_per_um"])
    miss = json.load(open(a.miss))
    sig_in = miss.pop("sigma", {})
    rows = [i for i, k in enumerate(keys) if k in miss and any(fnmatch.fnmatch(k, p) for p in a.select)
            and np.isfinite(Jf[i]).all()]
    cols = [AXES.index(x) for x in a.axes]
    J = Jf[np.ix_(rows, cols)] * np.array([SIGN[x] for x in a.axes])[None]
    r = np.array([miss[keys[i]] for i in rows])
    sigma = np.array([sig_in.get(keys[i], 1.0) for i in rows])
    du, after, s, keep = solve(J, r, sigma, a.gain, a.trust_um, a.rcond)
    print(f"{len(rows)} quantities, {len(cols)} axes; singular values {np.round(s / s[0], 3).tolist()} "
          f"(kept {int(keep.sum())}); weighted miss {np.linalg.norm(r / sigma):.2f} -> {np.linalg.norm(after / sigma):.2f}")
    print(f"{'axis':8s} {'GUI setpoint PV':22s} {'move (mm)':>10s}")
    for x, d in zip(a.axes, du):
        print(f"{x:8s} {GUI_PV[x]:22s} {d * 1e-3:+10.3f}")
    print("signs model->GUI:", {x: SIGN[x] for x in a.axes}, "(UNVERIFIED unless settled by a measured pair)")


if __name__ == "__main__":
    main()
