"""Stage D3: shots right after a TCAV phase flip, which the readback cuts let through.

The targets classify on-shots by the TCAV readbacks only (amplitude, phase within 1 deg of +-90 deg,
then +-0.2 deg of the step's median phase). After a flip the beam can lag the readback. Per
classified on-shot this measures, on the processed camera frame before any centring:
  - the streak width: rms of the profile along the time axis (columns), relative to the median of
    its (step, sign)'s kept shots; "unstreaked" = below UNSTREAKED of that median;
  - the centroid along the time axis, relative to the shots more than SETTLED_S after the slew
    (a phase error moves the whole streak), converted to degrees with the settled shots' own
    centroid-vs-readback slope;
against the time since the phase readback last sat more than 5 deg from this sign's +-90 deg
(targets_real.time_since_slew). Frames below the targets' low-signal floor (0.2 x the median
counts) are left out, as in build_targets.

Then it compares the current rule with drop-during-settle rules (also drop shots less than T s
after the slew) and with an image cut (drop unstreaked shots): shots dropped, unstreaked shots
left, and the change of the mean targets, next to dropping as many shots at random.

  ~/miniconda3/envs/slac-rl/bin/python scripts/stageD3_settle_check.py TEST_15668 E300_15671 E300_15673
-> results/stageD3/settle_check.npz (per-shot table + example frames), printed summary
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from xtcav_gpsr_tuning import targets_real as T  # noqa: E402

SETTLED_S = 3.0
UNSTREAKED = 0.6
RULES_S = (0.5, 0.75, 1.0)
N_RANDOM = 20
COLS = ("step", "sign", "t_since", "kept", "counts", "cx", "rms", "phase", "amp", "shot", "rel_rms", "dcx", "ddeg",
        "dphase")


def time_profile(frame):
    """Centroid and rms [px] of the profile along the time axis (columns)."""
    w = np.clip(frame.sum(axis=0), 0, None)
    w = w / w.sum()
    x = np.arange(len(w))
    c = (w * x).sum()
    return c, np.sqrt((w * (x - c) ** 2).sum())


def tv(a, b):
    return float(np.abs(a / a.sum() - b / b.sum()).sum())


def main():
    out = {}
    for name in sys.argv[1:]:
        ds, cls, steps, a, refs = T.load_dataset(name)
        since_all = T.time_since_slew(ds, cls)
        amp, ph = np.asarray(cls["amp"], float), np.asarray(cls["phase"], float)
        rows, frames = [], {}
        for g, ix in enumerate((cls["ix_plus"], cls["ix_neg"])):
            ix = np.asarray(ix, int)
            for step in np.unique(steps[steps >= 1]):
                keep, _, _ = T.select_shots(cls, steps, step, ("plus", "neg")[g], 0.2, 0.3, 5)
                for i in ix[steps[ix] == step]:
                    f = T.processed_frame(a, int(i), refs, int(step))
                    frames[int(i)] = f
                    prof = time_profile(f) if f.sum() > 0 else (np.nan, np.nan)
                    rows.append([step, g, since_all[i], i in keep, f.sum(), *prof, ph[i], amp[i], i])
        r = np.array(rows, float)
        st, sg, since, kept, counts, cx, rms, phase = (r[:, j] for j in range(8))
        live = counts > 0.2 * np.median(counts[counts > 0])
        kept = (kept == 1) & live
        rel, dcx, ddeg, dph = (np.full(len(r), np.nan) for _ in range(4))
        slope = {}
        for g in (0, 1):
            for s in np.unique(st):
                m = (st == s) & (sg == g) & live
                k = m & kept
                if k.sum() >= 3:
                    rel[m] = rms[m] / np.median(rms[k])
                ref = k & (since > SETTLED_S)
                if ref.sum() >= 3:
                    dcx[m] = cx[m] - np.median(cx[ref])
                    dph[m] = phase[m] - np.median(phase[ref])   # readback relative to the settled shots
            late = (sg == g) & kept & (since > SETTLED_S) & np.isfinite(dcx)
            slope[g] = np.polyfit(dph[late], dcx[late], 1)[0]            # px per deg of readback
            ddeg[sg == g] = dcx[sg == g] / slope[g]
        unstreaked = live & (rel < UNSTREAKED)
        print(f"\n{name}: {int(live.sum())} live classified "
              f"on-shots, {int(kept.sum())} kept by the current rule; centroid per readback degree "
              f"{slope[0]:+.0f} / {slope[1]:+.0f} px (+ / - streak)")
        print("  time since slew   kept   unstreaked kept   centroid lag + / - [deg of TCAV phase]   "
              "readback offset + / - [deg]")
        for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 5),
                       (5, 1e9)):
            m = kept & (since >= lo) & (since < hi)
            lag = [np.nanmedian(ddeg[m & (sg == g)]) for g in (0, 1)]
            rb = [np.nanmedian(dph[m & (sg == g)]) for g in (0, 1)]
            print(f"  {lo:4.2f}-{hi if hi < 1e8 else 'inf':<5} s   {m.sum():4d}   {int((m & unstreaked).sum()):3d}"
                  f"               {lag[0]:+.2f} / {lag[1]:+.2f}                              "
                  f"{rb[0]:+.3f} / {rb[1]:+.3f}")
        u = np.where(kept & unstreaked)[0]
        print("  unstreaked kept shots (step, sign, s after slew, width vs target):",
              ", ".join(f"{int(st[i])}{'+-'[int(sg[i])]} {since[i]:.1f}s {rel[i]:.2f}" for i in u))
        # rules on the mean targets
        rules = {f"settle {t_:g} s": since >= t_ for t_ in RULES_S}
        rules["image cut"] = ~unstreaked
        floors, res = [], {k: [] for k in rules}
        rng = np.random.default_rng(0)
        for s in np.unique(st):
            for g in (0, 1):
                m = np.where((st == s) & (sg == g) & kept)[0]
                if len(m) < 4:
                    continue
                ims = T.anchor_and_crop(np.stack([frames[int(r[i, 9])] for i in m])).double().numpy()
                ims /= ims.sum(axis=(-2, -1), keepdims=True)
                base = ims.mean(0)
                floors.append(0.5 * tv(ims[0::2].mean(0), ims[1::2].mean(0)))
                for k, rule in rules.items():
                    sub = rule[m]
                    n = int(sub.sum())
                    if n == len(m):
                        res[k].append((0.0, 0.0, 0.0, n))
                        continue
                    rand = np.median([tv(base, ims[rng.permutation(len(m))[:n]].mean(0)) for _ in range(N_RANDOM)])
                    res[k].append((1 - n / len(m), tv(base, ims[sub].mean(0)), rand, n))
        print(f"  current targets: median split-half floor {np.median(floors):.3f}")
        for k, v in res.items():
            v = np.array(v)
            ch = v[:, 0] > 0
            print(f"  {k:13s}: drops {100 * (kept & ~rules[k]).sum() / kept.sum():4.1f}% of kept shots, "
                  f"leaves {int((kept & rules[k] & unstreaked).sum())} unstreaked; changes {int(ch.sum())} targets "
                  f"by TV median {np.median(v[ch, 1]):.3f} (max {v[ch, 1].max():.3f}) vs {np.median(v[ch, 2]):.3f} "
                  f"for as many random shots; targets left with < 5 shots {int((v[:, 3] < 5).sum())}", flush=True)
        r[:, 3] = kept
        out[name] = np.column_stack([r, rel, dcx, ddeg, dph])
        early = [i for i in u if since[i] < 1.0]
        if name == "E300_15673" and early:                       # example frames for the figure
            ex = []
            u = early
            for i in u[:3]:
                m = np.where((st == st[i]) & (sg == sg[i]) & kept & (since > 1.0))[0]
                j = m[np.argmin(np.abs(rel[m] - 1))]
                ex += [frames[int(r[i, 9])], frames[int(r[j, 9])]]
            out["examples_15673"] = np.stack(ex).astype(np.float32)
            out["examples_meta"] = np.array(json.dumps([{"shot": int(r[i, 9]), "step": int(st[i]),
                                                          "sign": "+-"[int(sg[i])], "t_since": float(since[i])}
                                                         for i in u[:3]]))
    np.savez_compressed(REPO / "results" / "stageD3" / "settle_check.npz", columns=np.array(COLS), **out)


if __name__ == "__main__":
    main()
