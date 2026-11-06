"""Stage G, early MFFF model, step 1: carry the Stage F warm control (c_b3w2f_ema, 39 knobs, XTCAVF output) into the
37-knob MFFF frame (Ryan 11-05). The seven FF knobs now in the segment (Q5FF / Q4FF / Q3FF, XC1FF / XC3FF / YC1FF /
YC2FF) are DROPPED: each knob-facing layer's column is folded into its bias at the knob's reference value, the box
centre (the recorded 04-15 / golden setting the box was built around). The new BC20 inputs (S1ER_dkG / S2ER_dkG /
S3ER_dkG, Q19851kG / Q19871kG) get zero columns. Kept knobs are rescaled exactly as stageF_widen_cnf.remap.

The OUTPUT plane changes (XTCAVF -> MFFF), so this is only an initialisation: the reframed model predicts the XTCAVF
beam at the reference FF settings, and the fine-tune on the re-referenced table learns the MFFF beam. Verification
checks the knob surgery: at random old-box points with the FF knobs at their references and the new knobs at their
old-row values (0 asymmetry, launch quads at the campaigns' fixed values), the reframed model's observables equal the
original's; and the new zero columns are really ignored.

  PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_mfff/src \
    python scripts/stageG_reframe_cnf.py --ckpt <c_b3w2f final_ema.ckpt> --norm <mfff table>_norm.json --out <reframed.ckpt>
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

import twobunch_cnf
from twobunch_cnf.artifacts import flow_knob_space
from twobunch_cnf.knobs import KnobSpace
from twobunch_cnf.model import TwoBunchFlow, load_flow

DROP = ("Q5FFkG", "Q4FFkG", "Q3FFkG", "XC1FFkG", "XC3FFkG", "YC1FFkG", "YC2FFkG")
OLD_ROW = {"S1ER_dkG": 0.0, "S2ER_dkG": 0.0, "S3ER_dkG": 0.0, "Q19851kG": -63.76368742523523, "Q19871kG": 42.49972197426665}
KEYS = ("bunch_spacing", "drive_sigma_z", "witness_sigma_z", "drive_norm_emit_x",
        "energy_difference", "T_drive", "T_witness", "p_surv")


def reference(old):
    """Physical reference value of each dropped knob: its box centre."""
    return {k: 0.5 * (old.low[old.index(k)] + old.high[old.index(k)]) for k in DROP}


def remap(lin, old, new, ref, n_extra=0):
    """(W', b') with W' u' + b' = W u + b at every old point whose dropped knobs sit at ref."""
    W, b = lin.weight.detach().double(), lin.bias.detach().double()
    W_new = torch.zeros(W.shape[0], new.n + n_extra, dtype=W.dtype)
    b_new = b.clone()
    for i, k in enumerate(old.keys):
        span_old = old.high[i] - old.low[i] or 1.0
        if k in DROP:
            b_new += W[:, i] * (ref[k] - old.low[i]) / span_old
            continue
        j = new.index(k)
        s = (new.high[j] - new.low[j] or 1.0) / span_old
        o = (new.low[j] - old.low[i]) / span_old
        W_new[:, j] = W[:, i] * s
        b_new += W[:, i] * o
    if n_extra:
        W_new[:, new.n:] = W[:, old.n:]
    return W_new.to(lin.weight.dtype), b_new.to(lin.bias.dtype)


def reframe(flow, new, ref):
    old = flow_knob_space(flow)
    missing = [k for k in old.keys if k not in DROP and k not in new.keys]
    assert not missing, missing
    hp = dict(flow.hparams)
    hp.update(condition_dim=new.n, knob_low=list(new.low), knob_high=list(new.high), knob_keys=list(new.keys))
    out = TwoBunchFlow(**hp)
    state = copy.deepcopy(flow.state_dict())
    layers = [("encoder.0", 2), ("feas_head.0", 0), ("t_full_head.0", 0)]
    if flow.hparams.get("beam_latent_dim", 0):
        layers += [(f"latent_prior.{k}.0", 0) for k in range(2)]
    mods = dict(flow.named_modules())
    for prefix, n_extra in layers:
        state[f"{prefix}.weight"], state[f"{prefix}.bias"] = remap(mods[prefix], old, new, ref, n_extra)
    state["knob_low"] = torch.tensor(new.low, dtype=torch.float32)
    state["knob_high"] = torch.tensor(new.high, dtype=torch.float32)
    out.load_state_dict(state)
    return out.eval()


@torch.no_grad()
def verify(old, new_flow, ref, new_vals, n_points=16, n=1024, seed=0):
    g = torch.Generator().manual_seed(seed)
    so, sn = flow_knob_space(old), flow_knob_space(new_flow)
    phys = so.denormalize(torch.rand(n_points, so.n, generator=g, dtype=torch.float64))
    for k, v in ref.items():
        phys[:, so.index(k)] = v
    col = {k: i for i, k in enumerate(so.keys)}
    phys_new = torch.stack([phys[:, col[k]] if k in col else torch.full((n_points,), new_vals[k], dtype=phys.dtype)
                            for k in sn.keys], 1)
    z = (torch.randn(n, old.latent_dim, generator=g), torch.randn(n, old.latent_dim, generator=g))
    a = old.observables(so.normalize(phys).float(), n=n, z_drive=z[0], z_witness=z[1],
                        generator=torch.Generator().manual_seed(seed + 1))
    b = new_flow.observables(sn.normalize(phys_new).float(), n=n, z_drive=z[0], z_witness=z[1],
                             generator=torch.Generator().manual_seed(seed + 1))
    return {k: float(((b[k] - a[k]).abs() / a[k].abs().max().clamp_min(1e-30)).max()) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--norm", required=True, help="the MFFF table's norm.json (the training frame)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = Path(a.ckpt)
    old = load_flow(ck)
    new = KnobSpace.from_norm_json(a.norm)
    ref = reference(flow_knob_space(old))
    flow = reframe(old, new, ref)
    err = verify(old, flow, ref, OLD_ROW)
    hi = {k: new.high[new.index(k)] for k in OLD_ROW}
    err_hi = verify(old, flow, ref, hi)                     # zero columns: the new knobs are really ignored
    print(f"knobs {flow_knob_space(old).n} -> {new.n}; dropped {list(DROP)} at {json.dumps({k: round(v, 5) for k, v in ref.items()})}")
    print("max rel. observable difference (FF at reference, new knobs at old-row values):", json.dumps(err))
    print("  with the new knobs at their upper bound:", json.dumps(err_hi))
    # 1e-4 relative; the emittance 1e-3 (sqrt of a strongly cancelling covariance determinant amplifies the float32
    # rounding of the folded biases, ~3e-4 seen)
    tol = {k: (1e-3 if "emit" in k else 1e-4) for k in KEYS}
    if any(e[k] > tol[k] for e in (err, err_hi) for k in KEYS):
        sys.exit("reframed model does not reproduce the original")
    src = torch.load(ck, map_location="cpu", weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": flow.state_dict(), "hyper_parameters": dict(flow.hparams),
                "pytorch-lightning_version": src.get("pytorch-lightning_version"),
                "stageG_reframe": {"source": str(ck), "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                                   "twobunch_cnf": twobunch_cnf.__version__, "dropped_at": ref, "added": list(OLD_ROW),
                                   "verify": err, "verify_new_at_high": err_hi}}, out)
    print(out)


if __name__ == "__main__":
    main()
