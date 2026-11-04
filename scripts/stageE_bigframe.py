"""Stage E diagnostic: the whole model beam on DTOTR2, drive and witness separately, on a large frame.

For a fitted state: per step and TCAV setting (+V, -V, off), drive and witness charge centroids and
rms sizes [px] relative to the screen axis, and a figure of the full beam (600 x 400 px frame
around the off-image centroid, analysis 300 x 160 window drawn in) at the first / middle / last
window step of a few runs. CPU only.

  CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD/src ~/miniconda3/envs/slac-rl/bin/python \
      scripts/stageE_bigframe.py results/stageE/fits/E331_w2_gridclip.json E331 16021,16022,16028,16034
-> results/stageE/diag/bigframe_<tag>_<session>.{json,png}
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stageE_fit as E  # noqa: E402
from xtcav_gpsr_tuning.screen import NX, NY, PIXEL_UM, ScreenGrid, render_image  # noqa: E402

BIG = ScreenGrid(nx=600, ny=400)


def stats(v, q):
    w = q / q.sum(-1, keepdim=True)
    c = (w * v).sum(-1)
    return c, torch.sqrt((w * (v - c[:, None]) ** 2).sum(-1))


@torch.no_grad()
def main():
    fit = json.loads(Path(sys.argv[1]).read_text())
    session, runs = sys.argv[2], sys.argv[3].split(",")
    E.MODEL, E.RUN_GAIN, E.BEAM_FRAME = fit["model"], fit["run_gain"], fit.get("beam_frame", False)
    f = min(fit["fits"], key=lambda q: q["final_img_loss"])
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    _, _, models, tgts, metas, runs_of = E.make_models(fit["sessions"], fit["variant"], "full", "cpu", seed=f["seed"])
    E.load_state(models, f["state"])
    k = fit["sessions"].index(session)
    m, t, meta, spec = models[k], tgts[k], metas[k], {r["run"]: r for r in runs_of[k]}
    px = PIXEL_UM * 1e-6
    out, show = {}, []
    for run in runs:
        idx = [i for i, q in enumerate(meta) if q["run"] == run]
        win = [i for i in idx if meta[i]["step"] in spec[run]["window"]]
        pick = [win[0], win[len(win) // 2], win[-1]]
        rows = idx[::2]
        res = out.setdefault(run, [])
        for lo in range(0, len(rows), E.CHUNK):
            r = rows[lo:lo + E.CHUNK]
            beam, qd, qw = m._beam(m.knobs()[r], r)
            nd = m.n
            for name, sign in (("+V", 1.0), ("-V", -1.0), ("off", 0.0)):
                o = m._track(beam, sign, m.phi * 360.0)
                x, y = o.x / px, o.y / px * torch.exp(m.log_nu_y)
                (dxc, dxr), (dyc, dyr) = stats(x[:, :nd], qd), stats(y[:, :nd], qd)
                (wxc, wxr), (wyc, wyr) = stats(x[:, nd:], qw), stats(y[:, nd:], qw)
                for j, i in enumerate(r):
                    res.append({"step": meta[i]["step"], "scan": meta[i]["scan_deg"], "tcav": name,
                                "drive": [float(dxc[j]), float(dyc[j]), float(dxr[j]), float(dyr[j])],
                                "witness": [float(wxc[j]), float(wyc[j]), float(wxr[j]), float(wyr[j])],
                                "q_drive": float(qd[j].sum()), "q_witness": float(qw[j].sum())})
        for i in pick:
            beam, qd, qw = m._beam(m.knobs()[[i]], [i])
            off = m._track(beam, 0.0, 0.0)
            q = torch.cat([qd, qw], 1)
            x0, y0 = (q * off.x).sum() / q.sum(), (q * off.y).sum() / q.sum()
            s = 0 if float(t["images"][0, i].sum()) > 0 else 1
            o = m._track(beam, (1.0, -1.0)[s], m.phi * 360.0)
            img = render_image(o.x - x0, (o.y - y0) * torch.exp(m.log_nu_y), q, BIG, anchor="none")[0]
            show.append((run, meta[i]["step"], meta[i]["scan_deg"], s, img.numpy()))
        d = [e for e in res if e["tcav"] == "off"]
        print(f"{run}: TCAV-off drive y {min(e['drive'][1] for e in d):+.0f}..{max(e['drive'][1] for e in d):+.0f} px "
              f"(rms {np.median([e['drive'][3] for e in d]):.0f}), witness y {min(e['witness'][1] for e in d):+.0f}.."
              f"{max(e['witness'][1] for e in d):+.0f} px (rms {np.median([e['witness'][3] for e in d]):.0f}); "
              f"q_w/q_d {np.median([e['q_witness'] / e['q_drive'] for e in d]):.2f}", flush=True)
    tag = f"bigframe_{fit['tag']}_{session}"
    (E.OUT / "diag" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    n = len(show)
    fig, ax = plt.subplots(len(runs), 3, figsize=(12, 2.9 * len(runs)), squeeze=False)
    for a, (run, st, sv, s, im) in zip(ax.flat, show):
        a.imshow(im, origin="lower", cmap="viridis", vmin=0, vmax=float(np.percentile(im, 99.9)),
                 extent=(-BIG.nx / 2, BIG.nx / 2, -BIG.ny / 2, BIG.ny / 2))
        a.add_patch(plt.Rectangle((-NX / 2, -NY / 2), NX, NY, fill=False, ec="white", lw=0.8, ls="--"))
        a.set_title(f"{run} step {st} ({sv:+.2f}), slot {s}", fontsize=8)
        a.tick_params(labelsize=6)
    fig.suptitle(f"{fit['tag']}: full model beam, 600x400 px around the TCAV-off centroid (dashed: 300x160 window size)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(E.OUT / "diag" / f"{tag}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
