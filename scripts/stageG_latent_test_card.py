"""Jessie's conformal report card (facet2-conformal, `python -m facet2_conformal.report_card`) for a flow trained
without a beam latent (Ryan 11-26: the card on c_h_long_nolatent_ema, on the calibration set used for c_h_long_ema).

The card's 6D section conditions every flow on the latent its knobs predict (latent_prior_params); a flow without a
latent has none. This wrapper gives such a flow a stand-in that returns no latent and changes nothing else: same
arguments, same code, same output as the card itself. For a flow with a latent it is the card unchanged.

  cd /home/rwu4/photoinjector-rl/facet2-conformal
  CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg python /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/scripts/stageG_latent_test_card.py run \
      --model /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/models/c_h_long_nolatent_ema \
      --table /home/rwu4/photoinjector-rl/twobunch-s2e-rl/processed/cal_energyfb_uniform_2026-11-16_mfff_P4096_2026-11-17.h5 \
      --out /home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/results/stageG/latent_test/card/c_h_long_nolatent_ema \
      --device cuda --batch 16 --threads 16
"""
import sys

sys.path.insert(0, "/home/rwu4/photoinjector-rl/facet2-conformal")
from facet2_conformal.report_card import __main__ as card  # noqa: E402
from facet2_conformal.report_card import surrogate  # noqa: E402

_init = surrogate.TwoBunchCNFSurrogate.__init__


def init(self, *args, **kw):
    _init(self, *args, **kw)
    if not self.flow.hparams.get("beam_latent_dim", 0):
        self.flow.latent_prior_params = lambda knobs, k: (None, None)


surrogate.TwoBunchCNFSurrogate.__init__ = init
if __name__ == "__main__":
    card.main()
