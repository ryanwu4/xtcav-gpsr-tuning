"""Stage F warm-start control, step 1: carry c_b3w2 (37 knobs, one laser pulse length sigma_t_ps) into the 39-knob
Stage F frame (separate witness / drive pulse lengths d1 / d2, plus Q6EkG) without changing what it predicts on the
old rows. The knob-facing layers (twobunch_cnf.widen) see u = (x - lo) / span; for a knob the new frame keeps, the
column is rescaled as in widen_conditioning; the old sigma_t_ps column is split in half across d1 and d2, so at
d1 = d2 = sigma_t_ps (every old row) the layer output is unchanged; Q6EkG gets a zero column.

Verification: at random points of the OLD box, mapped to the new frame with d1 = d2 = sigma_t_ps, the widened
model's observables equal the original's (same base samples and latent draws) up to float32 rounding.

  PYTHONPATH=/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageF_retrain/src \
    python scripts/stageF_widen_cnf.py --ckpt <c_b3w2 final_ema.ckpt> --norm <pooled table>_norm.json --out <widened.ckpt>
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

ALIASES = {"distgen:t_dist:dists:d1:sigma_t:value": "sigma_t_ps",
           "distgen:t_dist:dists:d2:sigma_t:value": "sigma_t_ps"}
KEYS = ("bunch_spacing", "drive_sigma_z", "witness_sigma_z", "drive_norm_emit_x",
        "energy_difference", "T_drive", "T_witness", "p_surv")


def remap(lin, old, new, n_extra=0):
    """(W', b') with W' u' + b' = W u + b for every old row (new inputs first, then the n_extra kept as is)."""
    W, b = lin.weight.detach().double(), lin.bias.detach().double()
    W_new = torch.zeros(W.shape[0], new.n + n_extra, dtype=W.dtype)
    b_new = b.clone()
    feeds = {k: [j for j, kn in enumerate(new.keys) if kn == k or ALIASES.get(kn) == k] for k in old.keys}
    for i, k in enumerate(old.keys):
        if not feeds[k]:
            raise ValueError(f"the new frame has no column for {k}")
        span_old = old.high[i] - old.low[i] or 1.0
        share = 1.0 / len(feeds[k])
        for j in feeds[k]:
            s = (new.high[j] - new.low[j] or 1.0) / span_old
            o = (new.low[j] - old.low[i]) / span_old
            W_new[:, j] = share * W[:, i] * s
            b_new += share * W[:, i] * o
    if n_extra:
        W_new[:, new.n:] = W[:, old.n:]
    return W_new.to(lin.weight.dtype), b_new.to(lin.bias.dtype)


def widen(flow, new):
    old = flow_knob_space(flow)
    hp = dict(flow.hparams)
    hp.update(condition_dim=new.n, knob_low=list(new.low), knob_high=list(new.high), knob_keys=list(new.keys))
    wide = TwoBunchFlow(**hp)
    state = copy.deepcopy(flow.state_dict())
    layers = [("encoder.0", 2), ("feas_head.0", 0), ("t_full_head.0", 0)]
    if flow.hparams.get("beam_latent_dim", 0):
        layers += [(f"latent_prior.{k}.0", 0) for k in range(2)]
    mods = dict(flow.named_modules())
    for prefix, n_extra in layers:
        state[f"{prefix}.weight"], state[f"{prefix}.bias"] = remap(mods[prefix], old, new, n_extra)
    state["knob_low"] = torch.tensor(new.low, dtype=torch.float32)
    state["knob_high"] = torch.tensor(new.high, dtype=torch.float32)
    wide.load_state_dict(state)
    return wide.eval()


@torch.no_grad()
def verify(old, wide, q6e, n_points=16, n=1024, seed=0):
    g = torch.Generator().manual_seed(seed)
    so, sw = flow_knob_space(old), flow_knob_space(wide)
    phys = so.denormalize(torch.rand(n_points, so.n, generator=g, dtype=torch.float64))
    col = {k: i for i, k in enumerate(so.keys)}
    phys_new = torch.stack([phys[:, col[k]] if k in col else phys[:, col[ALIASES[k]]] if k in ALIASES
                            else torch.full((n_points,), q6e[k], dtype=phys.dtype) for k in sw.keys], 1)
    z = (torch.randn(n, old.latent_dim, generator=g), torch.randn(n, old.latent_dim, generator=g))
    a = old.observables(so.normalize(phys).float(), n=n, z_drive=z[0], z_witness=z[1],
                        generator=torch.Generator().manual_seed(seed + 1))
    b = wide.observables(sw.normalize(phys_new).float(), n=n, z_drive=z[0], z_witness=z[1],
                         generator=torch.Generator().manual_seed(seed + 1))
    return {k: float(((b[k] - a[k]).abs() / a[k].abs().max().clamp_min(1e-30)).max()) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="c_b3w2 training checkpoint (final_ema.ckpt)")
    ap.add_argument("--norm", required=True, help="pooled table norm.json (the training frame)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = Path(a.ckpt)
    old = load_flow(ck)
    new = KnobSpace.from_norm_json(a.norm)
    so = flow_knob_space(old)
    held = {k: v for k, v in json.loads(Path(a.norm).read_text()).get("knob_baseline", {}).items()}
    q6e = {k: held.get(k, 0.5 * (new.low[new.index(k)] + new.high[new.index(k)]))
           for k in new.keys if k not in so.keys and k not in ALIASES}
    wide = widen(old, new)
    err = verify(old, wide, q6e)
    err_q = verify(old, wide, {k: new.high[new.index(k)] for k in q6e})   # the zero columns really are ignored
    added = sorted(set(new.keys) - set(so.keys))
    print(f"knobs {so.n} -> {new.n}; added {added}; sigma_t_ps split over {[k for k in ALIASES if k in new.keys]}")
    print("max rel. observable difference on old rows:", json.dumps(err))
    print("  with the new-only knobs at their upper bound:", json.dumps(err_q))
    if max(max(err.values()), max(err_q.values())) > 1e-4:
        sys.exit("widened model does not reproduce the original")
    src = torch.load(ck, map_location="cpu", weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": wide.state_dict(), "hyper_parameters": dict(wide.hparams),
                "pytorch-lightning_version": src.get("pytorch-lightning_version"),
                "stageF_widen": {"source": str(ck), "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                                 "twobunch_cnf": twobunch_cnf.__version__, "aliases": ALIASES,
                                 "added": added, "verify": err, "verify_new_at_high": err_q}}, out)
    print(out)


if __name__ == "__main__":
    main()
