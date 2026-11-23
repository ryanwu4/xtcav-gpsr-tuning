"""One session's half of a joint E300 + E331 fit as a single-session fit JSON, so the single-session tools (Bmad probe
and its scoring, input limits, sensitivity) can use it. stageG_extract_e331.py for either session (11-22).

In a bound fit (variant A) a session's inputs are the shared delta_raw except its session knobs (delta_sess_raw); the
extracted state folds them into one delta_raw. The session knobs are SESSION_KNOBS_A plus the fit's own
session_priors.session_knobs. Everything else (per-run settings, session offsets, streak, blur, spectrometer tweaks,
FF settings) is the session model's own. Checked on writing: the rebuilt single-session model reproduces the joint
fit's input pulls of that session. Its image loss differs a little from the joint fit's term (the noise weights' median
is taken over the fitted sessions' targets).

  python scripts/stageG_extract_session.py results/stageE/fits/E300+E331_H_long_bound.json --session E300
-> results/stageE/fits/<session>_from_<joint tag>.json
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
    ap.add_argument("--session", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    d = json.loads((REPO / a.fit).read_text())
    ses = a.session
    k1 = d["sessions"].index(ses)
    best = min(d["fits"], key=lambda q: q["final_img_loss"])
    st = dict(best["state"][k1])
    if "delta_sess_raw" in st:
        own = set(F.SESSION_KNOBS_A) | set(d.get("session_priors", {}).get("session_knobs", []))
        mask = np.array([k in own for k in best["pulls"][ses]])
        st["delta_raw"] = np.where(mask, np.asarray(st.pop("delta_sess_raw")), np.asarray(st["delta_raw"])).tolist()
    f = {"seed": best["seed"], "final_img_loss": best["per_session_img"][ses], "loss_last": None,
         "fit_seconds": best["fit_seconds"], "per_session_img": {ses: best["per_session_img"][ses]},
         "per_image_tv": [best["per_image_tv"][k1]], "meta": [best["meta"][k1]], "state": [st],
         "per_run": {k: v for k, v in best["per_run"].items() if k.startswith(ses + "/")},
         "pulls": {ses: best["pulls"][ses]}, "blur_px": [best["blur_px"][k1]],
         "ff": {ses: best.get("ff", {}).get(ses, {})}}
    out = copy.deepcopy({k: v for k, v in d.items() if k not in ("fits", "score_full")})
    tag = f"{ses}_from_{d['tag']}"
    out.update({"tag": tag, "sessions": [ses], "extracted_from": a.fit, "fits": [f],
                "score_full": {"seed": d["score_full"]["seed"],
                               "rows": [r for r in d["score_full"]["rows"] if r["session"] == ses],
                               "summary": {k: v for k, v in d["score_full"]["summary"].items() if k.startswith(ses)}}})
    F.configure_from_fit(out)
    _, _, models, _, _, _ = F.make_models([ses], "A", "win", a.device)
    F.load_state(models, [st])
    names, p = F.input_pulls(models[0])
    want = dict(best["pulls"][ses])
    want.update({f"ff:{k}": v["pull"] for k, v in best.get("ff", {}).get(ses, {}).items()})
    got = dict(zip(names, p.cpu().numpy().tolist()))
    err = max(abs(got[k] - want[k]) for k in want)
    assert err < 1e-6, f"{ses} pulls not reproduced (max error {err:.2e})"
    dst = REPO / "results/stageE/fits" / f"{tag}.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{dst.name}: {ses} pulls reproduced (max error {err:.1e}); image term {f['final_img_loss']:.4f}")


if __name__ == "__main__":
    main()
