"""scripts/stageG_stage1_surrogate_images.py for a flow trained without a beam latent (beam-latent test, Ryan 11-22).
That script samples with the latent at its prior mean and so asks every flow for latent_prior_params; a flow without
a latent has none. This wrapper gives such a flow a stand-in that returns no latent, and changes nothing for flows
that have one. Same arguments and output (results/stageG/stage1/surrogate/<tag>_images.json).

  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD/src python scripts/stageG_latent_test_images.py --tag with2abc_tw512_nolatent
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("images", Path(__file__).resolve().parent / "stageG_stage1_surrogate_images.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
_load = M.load_flow


def load_flow(*args, **kw):
    flow = _load(*args, **kw)
    if not flow.hparams.get("beam_latent_dim", 0):
        flow.latent_prior_params = lambda knobs, k: (None, None)
    return flow


M.load_flow = load_flow
if __name__ == "__main__":
    M.main()
