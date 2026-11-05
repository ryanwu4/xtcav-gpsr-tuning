"""The 3(b) summary row (stageE_log 11-04 ~18:05) for each fit result: image loss per session; median over runs of the
fitted-window TV per session (streaked runs); E331 held-out TV and model / measured separation (medians over runs of score_full's
per-run values); E331 TCAV voltage (veff_frac, as applied); E331 L2 / L1 session offsets; the largest pull and its knob; on Stage F bundles the pulse-length pulls.

  python scripts/stageF_fit_summary.py results/stageE/fits/E331_F3b.json [more fit jsons ...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def row(path):
    d = json.loads(Path(path).read_text())
    f = min(d["fits"], key=lambda x: x["final_img_loss"])          # best restart, as score_full
    s = d["score_full"]["summary"]
    out = {"tag": d["tag"], "img": f["final_img_loss"], **{f"img {k}": v for k, v in f["per_session_img"].items()}}
    for sess in d["sessions"]:
        runs = {k: v for k, v in s.items() if k.startswith(sess + "/") and str(v.get("image", "")).startswith("streaked")}
        out[f"{sess} fit TV"] = med([v["fit"]["tv"] for v in runs.values()])
        if sess == "E331":
            out["E331 held-out"] = med([v["heldout"]["tv"] for v in runs.values() if v.get("heldout")])
            out["E331 sep"] = med([v["fit"]["sep_ratio_median"] for v in runs.values()])
    e331 = [v for k, v in f["per_run"].items() if k.startswith("E331/")]   # the applied values (after any bound)
    if e331:
        out.update({k: e331[0][k] for k in ("veff_frac", "l2_session_deg", "l1_session_deg")})
    for sess, p in f["pulls"].items():   # Stage F bundles: the two laser pulse lengths, in prior sigmas
        for k, lab in (("distgen:t_dist:dists:d1:sigma_t:value", "W"), ("distgen:t_dist:dists:d2:sigma_t:value", "D")):
            if k in p:
                out[f"{sess} sigt {lab} pull"] = p[k]
    pulls = [(abs(v), f"{sess}:{k}", v) for sess, p in f["pulls"].items() for k, v in p.items()]
    _, knob, v = max(pulls)
    out["max pull"] = f"{v:+.2f} {knob}"
    return out


if __name__ == "__main__":
    rows = [row(p) for p in sys.argv[1:]]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    for r in rows:
        print(" | ".join(f"{k} {r[k]:.3f}" if isinstance(r.get(k), float) else f"{k} {r[k]}" for k in keys if k in r))
