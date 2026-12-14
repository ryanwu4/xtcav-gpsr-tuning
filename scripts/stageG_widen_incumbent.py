"""Retrain fine-tune arm (Ryan 12-12: "have finetune on another gpu and check performance"): the current surrogate
(models/c_h_long_nolatent_ema, 35 inputs) widened to the 39-input retrain frame with facet2-twobunch-cnf's
twobunch_cnf.widen.widen_conditioning, which reproduces the old model EXACTLY: the 35 old inputs are matched by name
(the four horizontal mover offsets rescaled for their wider range), the four new BC20 quads get zero columns. Saved
as a checkpoint for train.py --init-ckpt (state_dict + hyper_parameters), after a check that old and widened models
give the same observables at random knobs inside the old box (new quads at random values).
  python scripts/stageG_widen_incumbent.py OUT.ckpt          (slac-rl; CPU)"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/rwu4/photoinjector-rl/facet2-twobunch-cnf/src")
sys.path.insert(0, "/home/rwu4/photoinjector-rl/twobunch-s2e-rl/.worktrees/stageG_retrain3/src")
from twobunch_cnf.knobs import KnobSpace  # noqa: E402
from twobunch_cnf.model import TwoBunchFlow  # noqa: E402
from twobunch_cnf.widen import widen_conditioning  # noqa: E402
from twobunch_s2e_rl.datagen.sweep_params import resolve_sweep_set  # noqa: E402

SRC = Path("/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/models/c_h_long_nolatent_ema/model.ckpt")
out = Path(sys.argv[1])
ck = torch.load(SRC, map_location="cpu", weights_only=False)
old = TwoBunchFlow(**ck["hyper_parameters"])
old.load_state_dict(ck["state_dict"])
old.eval()
keys, lo, hi, _ = resolve_sweep_set("xtcav29_l0b25_inj13f")
new = KnobSpace.from_lists(list(keys), [float(v) for v in lo], [float(v) for v in hi])
wide = widen_conditioning(old, new)
old_space = KnobSpace.from_lists(ck["hyper_parameters"]["knob_keys"], ck["hyper_parameters"]["knob_low"], ck["hyper_parameters"]["knob_high"])

g = torch.Generator().manual_seed(12)
u_old = torch.rand(6, old_space.n, generator=g, dtype=torch.float64)
phys_old = old_space.denormalize(u_old)
phys_new = torch.empty(6, new.n, dtype=torch.float64)
for j, k in enumerate(new.keys):
    phys_new[:, j] = phys_old[:, old_space.index(k)] if k in old_space.keys else new.low[j] + torch.rand(6, generator=g, dtype=torch.float64) * (new.high[j] - new.low[j])
u_new = new.normalize(phys_new)
z = (torch.randn(64, old.hparams["latent_dim"], generator=g), torch.randn(64, old.hparams["latent_dim"], generator=g))
with torch.no_grad():
    a = old.observables(u_old.float(), n=64, z_drive=z[0], z_witness=z[1])
    b = wide.observables(u_new.float(), n=64, z_drive=z[0], z_witness=z[1])
worst = 0.0
for k in a:
    if torch.is_tensor(a[k]) and a[k].is_floating_point():
        worst = max(worst, float((a[k] - b[k]).abs().max() / (a[k].abs().max() + 1e-12)))
print(f"widened {old_space.n} -> {new.n} inputs; worst relative difference of the observables: {worst:.2e}")
assert worst < 1e-4, "widened model does not reproduce the old one"
torch.save({"state_dict": wide.state_dict(), "hyper_parameters": dict(wide.hparams),
            "note": f"{SRC} widened to xtcav29_l0b25_inj13f (stageG_widen_incumbent.py)"}, out)
print("written", out)
