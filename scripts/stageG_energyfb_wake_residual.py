"""Energy-feedback wake correction: per-section scale, the wake loss it makes up, and the residual the one-shot
formula leaves at each feedback point (final pass), over a feedback probe's rows.
  python scripts/stageG_energyfb_wake_residual.py s2e_efb2_E331_prior
One-shot: coef = 1 + (target - p_end) / (p_end - p_start) treats the beam's whole gain as scalable, but the wake loss
W does not scale with the gradient, so the beam ends W (coef - 1) ~ W^2 / gain high (printed as 'predicted')."""
import glob
import json
import sys

import numpy as np

d = f"data/{sys.argv[1]}"
rows = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/sample_*.json"))]
rows = [r for r in rows if "energy_feedback" in r]
SEC = (("L0B", None, "BX0FBEG"), ("L1", "BX0FBEG", "BC11CBEG"), ("L2", "BC11CBEG", "ENDL2F"), ("L3", "ENDL2F", "ENDL3F_2"))
print(f"{d}: {len(rows)} rows")
print("section  scale median (min..max)        wake loss made up MeV (% of gain)   residual at end, final pass: median (min..max) MeV, %   predicted MeV")
for sec, start, end in SEC:
    sc, wake, res, pred, rel = [], [], [], [], []
    for r in rows:
        e = r["energy_feedback"]; s = e["sections"][sec]; T = e["targets_eV"]
        gain = T[end] - (T[start] if start else np.nan)
        w = T[end] - s["pz_before_eV"]                      # shortfall before this section's correction
        sp = r["specs"].get(end, {})
        if "mean_energy_eV" not in sp:
            continue
        sc.append(s["scale"]); wake.append(w)
        res.append(sp["mean_energy_eV"] - T[end]); rel.append(res[-1] / T[end])
        pred.append(w * (s["scale"] - 1.0))
    sc, wake, res, pred, rel = map(np.array, (sc, wake, res, pred, rel))
    g = (rows[0]["energy_feedback"]["targets_eV"][end] - rows[0]["energy_feedback"]["targets_eV"][start]) if start else np.nan
    print(f"{sec:4s} {np.median(sc):.4f} ({sc.min():.4f}..{sc.max():.4f})   {np.median(wake)/1e6:+8.2f} ({100*np.median(wake)/g if start else float('nan'):+.2f} %)"
          f"   {np.median(res)/1e6:+.3f} ({res.min()/1e6:+.3f}..{res.max()/1e6:+.3f}), {100*np.median(rel):+.4f} %   {np.median(pred)/1e6:+.3f}")
