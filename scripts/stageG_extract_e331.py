"""Stage G: the E331 half of a joint E300 + E331 fit as an E331-only fit JSON, so the E331 Bmad-check tools
(stageF_make_bmad_probe.py, stageF_score_bmad_probe.py, stageF_probe_moments.py: single-session fits only) can use it.

Variant A: the E331 model's inputs are delta_raw (shared) except its session knobs (delta_sess_raw); the extracted
state folds them into one delta_raw. Everything else (per-run settings, session offsets, streak, blur, spectrometer
tweaks, FF settings) is the E331 model's own. Checked: the rebuilt E331-only model reproduces the joint fit's E331
input pulls. Its image loss differs a little from the joint fit's E331 term (the noise weights' median is taken over
the fitted sessions' targets).

  python scripts/stageG_extract_e331.py results/stageE/fits/E300+E331_A_G_scratch_subJ05.json
-> results/stageE/fits/E331_from_<joint tag>.json
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    assert d["sessions"] == ["E300", "E331"], d["sessions"]
    k1 = d["sessions"].index("E331")
    best = min(d["fits"], key=lambda q: q["final_img_loss"])
    st = dict(best["state"][k1])
    if "delta_sess_raw" in st:
        knobs = list(best["pulls"]["E331"])
        mask = np.array([k in F.SESSION_KNOBS_A for k in knobs])
        raw = np.where(mask, np.asarray(st.pop("delta_sess_raw")), np.asarray(st["delta_raw"]))
        st["delta_raw"] = raw.tolist()
    f = {"seed": best["seed"], "final_img_loss": best["per_session_img"]["E331"], "loss_last": None,
         "fit_seconds": best["fit_seconds"], "per_session_img": {"E331": best["per_session_img"]["E331"]},
         "per_image_tv": [best["per_image_tv"][k1]], "meta": [best["meta"][k1]], "state": [st],
         "per_run": {k: v for k, v in best["per_run"].items() if k.startswith("E331/")},
         "pulls": {"E331": best["pulls"]["E331"]}, "blur_px": [best["blur_px"][k1]],
         "ff": {"E331": best.get("ff", {}).get("E331", {})}}
    out = copy.deepcopy({k: v for k, v in d.items() if k not in ("fits", "score_full")})
    tag = f"E331_from_{d['tag']}"
    out.update({"tag": tag, "sessions": ["E331"], "extracted_from": a.fit, "fits": [f],
                "score_full": {"seed": d["score_full"]["seed"],
                               "rows": [r for r in d["score_full"]["rows"] if r["session"] == "E331"],
                               "summary": {k: v for k, v in d["score_full"]["summary"].items() if k.startswith("E331")}}})
    dst = REPO / "results/stageE/fits" / f"{tag}.json"
    # check: the rebuilt E331-only model has the joint fit's E331 input pulls
    F.configure_from_fit(out)
    _, _, models, tgts, _, _ = F.make_models(["E331"], "A", "win", a.device)
    F.load_state(models, [st])
    names, p = F.input_pulls(models[0])
    want = dict(best["pulls"]["E331"])
    want.update({f"ff:{k}": v["pull"] for k, v in best.get("ff", {}).get("E331", {}).items()})
    got = dict(zip(names, p.cpu().numpy().tolist()))
    err = max(abs(got[k] - want[k]) for k in want)
    assert err < 1e-6, f"E331 pulls not reproduced (max error {err:.2e})"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{dst.name}: E331 pulls reproduced (max error {err:.1e}); E331 image term {f['final_img_loss']:.4f}")


if __name__ == "__main__":
    main()
