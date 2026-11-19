"""Progression slide for a current E331 fit, after the 11-02 one (stageD3_ablation.py + stageD3_figures.figure_progression;
Ryan 11-19): what each part of the fit contributes, and the Bmad image of the fitted state.

  render   GPU. The fit's own E331 model (run_stageE_fit.configure_from_fit). Starting from the model at its priors
           (a fresh model: inputs at the prior centres, per-run shifts 0, scan gains 1, session L1 / L2 at their prior
           centres, nominal streak, energy scale 1, start blur), the fit's parameter groups are switched to their fitted
           values, nothing refitted, all 8 on/off combinations:
             inputs  machine inputs (surrogate inputs + FF settings)
             phase   per-run L1 / L2 shifts, scan gains, session L1 / L2 offsets
             image   blur, streak voltage, energy scale, time-axis terms
           Scored on every fitted step. Images of every combination at one typical fitted step of three runs, one per
           cathode laser delay setting (the run with the median final error in its group; the step whose final error
           is closest to the run's median), and the Bmad image of the fitted state at the same steps (the probe's
           tracked beam through the same render, stageF_score_bmad_probe.render).
  figure   CPU. Measured, the greedy cumulative path none -> all (each row adds the group that lowers the mean error
           most), Bmad; right: each run's mean error over its fitted steps (Bmad: data/<probe>/score.json).

  PYTHONPATH=$PWD/src XTCAV_TWOBUNCH_ROOT=<twobunch>/.worktrees/stageG_mfff CUDA_VISIBLE_DEVICES=0 \\
    python scripts/stageG_efb_progression.py render --fit E331_H_long_limits --probe s2e_efb_probe_E331_limits
  python scripts/stageG_efb_progression.py figure --fit E331_H_long_limits [--copy lab-notebook image name]
-> results/stageG/figures/progression_<fit>.{npz,json,png}
"""
import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "stageG" / "figures"
GROUPS = {"inputs": ["delta_raw", "ff_pull"],
          "phase": ["l1_shift_deg", "l2_shift_deg", "l2_gain_m1", "l1_session_deg", "l2_session_deg"],
          "image": ["blur_u", "veff_frac", "log_nu_y", "dtr"]}
GROUP_HEAD = {"inputs": "Machine\ninputs", "phase": "L1, L2 phases\n+ scan gain", "image": "Image\ncalibration"}
RUN_COLORS = ("#eb6834", "#1baf7a", "#2a78d6")
INK, MUTED, FAINT, BAND = "#22262E", "#6B7280", "#C9CDD4", "#F1F2F5"


def name_of(on):
    return "+".join(on) or "none"


def render(a):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_stageE_fit as F
    import stageF_score_bmad_probe as S

    d = json.loads((REPO / "results" / "stageE" / "fits" / f"{a.fit}.json").read_text())
    F.configure_from_fit(d)
    cfg, _, models, tgts, metas, _ = F.make_models(["E331"], "A", "win", "cuda")
    m, t, meta = models[0], tgts[0], metas[0]
    unfitted = F.state(models)[0]
    final = min(d["fits"], key=lambda q: q["final_img_loss"])["state"][0]
    assert set(final) == set(unfitted) == {k for g in GROUPS.values() for k in g}, (sorted(final), sorted(unfitted))
    n_par = {g: int(sum(np.asarray(final[k]).size for k in ks)) for g, ks in GROUPS.items()}
    B = m.base.shape[0]
    has = (t["images"].sum(dim=(-2, -1)) > 0).cpu().numpy()                  # (2, B): which streak sign was measured
    slot = np.where(has[0], 0, np.where(has[1], 1, -1))
    sep = {q["run"]: q["separation_ps"] for q in F.e331_runs()}

    combos, tv = {}, {}
    for on in itertools.chain.from_iterable(itertools.combinations(GROUPS, k) for k in range(4)):
        st = {k: (final[k] if any(k in GROUPS[g] for g in on) else v) for k, v in unfitted.items()}
        F.load_state(models, [st])
        with torch.no_grad():
            ev = F.evaluate(models, tgts, cfg)[0]
        p = np.asarray(ev["per_image_tv"], float)                           # (2, B)
        tv[name_of(on)] = np.where(slot >= 0, p[np.clip(slot, 0, 1), np.arange(B)], np.nan)
        combos[name_of(on)] = {"on": list(on), "img": float(ev["img"])}
        print(f"{name_of(on):22s} image loss {ev['img']:.4f}   mean TV over streaked steps {np.nanmean(tv[name_of(on)]):.3f}", flush=True)

    # Bmad rows of the fitted state
    pdir = REPO / "data" / a.probe
    probe = json.loads((pdir / "probe.json").read_text())
    idx = {(r["run"], r["step"]): r["idx"] for r in probe["rows"] if r["point"] == "fit"}
    sc = {(r["run"], r["step"]): r["tv_bmad_fit"] for r in json.loads((pdir / "score.json").read_text())["rows"] if r["point"] == "fit"}

    # one run per laser delay setting, one typical step each
    fin = tv[name_of(tuple(GROUPS))]
    rows_of = {}
    for i, q in enumerate(meta):
        if slot[i] >= 0 and (q["run"], q["step"]) in sc:
            rows_of.setdefault(q["run"], []).append(i)
    run_mean = {r: float(np.mean(fin[ii])) for r, ii in rows_of.items()}
    show = []
    for s in sorted({sep[r] for r in rows_of}):
        grp = sorted((r for r in rows_of if sep[r] == s), key=lambda r: run_mean[r])
        r = grp[(len(grp) - 1) // 2]                                         # median run of the group (lower of two)
        i = min(rows_of[r], key=lambda i: abs(fin[i] - np.median(fin[rows_of[r]])))
        show.append({"run": r, "row": int(i), "step": int(meta[i]["step"]), "scan_deg": float(meta[i]["scan_deg"]),
                     "separation_ps": float(s), "slot": int(slot[i]), "group_runs": grp})
        print(f"laser delay setting {s}: runs {grp} -> {r}, step {meta[i]['step']} (scan {meta[i]['scan_deg']:+.2f} deg)", flush=True)

    cache = {}
    for k, q in enumerate(show):
        i, s = q["row"], q["slot"]
        cache[f"real_{k}"] = t["images"][s, i].float().cpu().numpy()
        for name, c in combos.items():
            st = {kk: (final[kk] if any(kk in GROUPS[g] for g in c["on"]) else v) for kk, v in unfitted.items()}
            F.load_state(models, [st])
            with torch.no_grad():
                im = m.forward_full(rows=[i])[0][s, 0]
            cache[f"{name}_{k}"] = im.float().cpu().numpy()
            q.setdefault("tv", {})[name] = float((im - t["images"][s, i]).abs().sum())
        F.load_state(models, [final])
        h5 = pdir / f"sample_{idx[(q['run'], q['step'])]:05d}_XTCAVF.h5"
        with torch.no_grad():
            beam, qd, qw, _ = S.bmad_beam(m, h5)
            bi = S.render(m, beam, qd, qw, i)[0][s, 0]
        cache[f"bmad_{k}"] = bi.float().cpu().numpy()
        q["tv"]["bmad"] = float((bi - t["images"][s, i]).abs().sum())
        print(q["run"], {n: round(v, 3) for n, v in q["tv"].items()}, "score.json Bmad", round(sc[(q["run"], q["step"])], 3), flush=True)

    per_run = {r: {name: float(np.mean(v[ii])) for name, v in tv.items()} for r, ii in rows_of.items()}
    for r, ii in rows_of.items():
        per_run[r]["bmad"] = float(np.mean([sc[(meta[i]["run"], meta[i]["step"])] for i in ii]))
        per_run[r]["n"] = len(ii)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"progression_{a.fit}.npz", **cache)
    (OUT / f"progression_{a.fit}.json").write_text(json.dumps(
        {"fit": a.fit, "probe": a.probe, "model": d["model"], "combos": combos, "n_par": n_par, "show": show,
         "per_run": per_run, "separation_ps": {r: float(sep[r]) for r in rows_of},
         "n_steps": int(sum(len(v) for v in rows_of.values())), "n_runs": len(rows_of)}, indent=1))
    print(f"-> {OUT / f'progression_{a.fit}.npz'}")


def figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    J = json.loads((OUT / f"progression_{a.fit}.json").read_text())
    C = np.load(OUT / f"progression_{a.fit}.npz")
    show, per_run, runs = J["show"], J["per_run"], list(J["per_run"])
    w = np.array([per_run[r]["n"] for r in runs], float)
    mean = lambda name: float(np.sum(w * np.array([per_run[r][name] for r in runs])) / w.sum())
    path, on = ["none"], ()
    while len(on) < 3:                                           # greedy: add the group that lowers the mean error most
        on = min((tuple(g for g in GROUPS if g in on or g == h) for h in GROUPS if h not in on), key=lambda o: mean(name_of(o)))
        path.append(name_of(on))
    order = [g for g in path[-1].split("+")]                    # matrix columns in GROUPS order
    rows = path + ["bmad"]

    W, img_w = 11.5, 1.62
    img_h = img_w * 160 / 300
    gap_x, gap_y = 0.07, 0.07
    x_mat, w_mat = 0.30, 3.05
    u0, u1 = -1.45, 3.0
    ux = lambda u: x_mat + (u - u0) / (u1 - u0) * w_mat
    x_img = x_mat + w_mat + 0.18
    x_dot = x_img + 3 * img_w + 2 * gap_x + 0.42
    w_dot = W - x_dot - 0.30
    top_title, head, obj_gap, bmad_gap, bottom = 1.42, 0.62, 0.34, 0.30, 0.62
    H = top_title + head + img_h + obj_gap + len(rows) * img_h + (len(rows) - 1) * gap_y + bmad_gap + bottom
    y_obj = H - top_title - head - img_h
    y_rows, y = [], y_obj - obj_gap
    for k in range(len(rows)):
        y -= img_h
        y_rows.append(y)
        y -= gap_y + (bmad_gap if k == len(rows) - 2 else 0.0)
    fig = plt.figure(figsize=(W, H), facecolor="white")
    fx, fy = (lambda x: x / W), (lambda y: y / H)
    for yb in (y_obj, y_rows[len(path) - 1]):                    # tinted bands: measured and final fit
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (fx(0.12), fy(yb - 0.05)), fx(W - 0.24), fy(img_h + 0.10), boxstyle="round,pad=0,rounding_size=0.006",
            transform=fig.transFigure, facecolor=BAND, edgecolor="none", zorder=-1))

    fig.text(fx(0.30), fy(H - 0.30), "What each part of the current fit contributes", fontsize=13.5,
             fontweight="bold", color=INK, va="center")
    fig.text(fx(0.30), fy(H - 0.56),
             f"One machine state fitted to the {J['n_runs']} streaked E331 L2 scans at once ({J['n_steps']} steps, plus one TCAV-off run) with the latest "
             "surrogate; every machine input limited\nto 2 σ of its prior. Each row starts from the model at its priors and switches "
             "the marked parameter groups to their fitted values, with nothing refitted.\nBottom row: the fitted state tracked in "
             "Bmad and put through the same screen model. Images: one typical fitted step per run, time horizontal and\nenergy "
             "vertical, colour scale set by the measured image. TV in each panel = image error at that step (0 = identical, 2 = no overlap).",
             fontsize=8.6, color=MUTED, va="top", linespacing=1.45)

    am = fig.add_axes([fx(x_mat), fy(y_rows[-1]), fx(w_mat), fy(y_obj + img_h - y_rows[-1])])
    am.set_xlim(u0, u1); am.set_ylim(y_rows[-1], y_obj + img_h); am.axis("off"); am.set_facecolor("none")
    for c, g in enumerate(GROUPS):
        fig.text(fx(ux(c + 0.5)), fy(y_obj + img_h + 0.10), f"{GROUP_HEAD[g]}\n({J['n_par'][g]})", ha="center",
                 va="bottom", fontsize=7.6, color=INK, linespacing=1.15)
    am.text(-0.2, y_obj + img_h / 2, "Measured", ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
    am.text(1.5, y_obj + img_h / 2, "the fit target:\nshot-averaged\nscreen image", ha="center", va="center",
            fontsize=7.8, color=MUTED, linespacing=1.2)
    for k, name in enumerate(rows):
        yc = y_rows[k] + img_h / 2
        if name == "bmad":
            am.text(1.5, yc, "Bmad tracking of the final fit's\nmachine inputs, same phases\nand image calibration",
                    ha="center", va="center", fontsize=7.8, color=MUTED, linespacing=1.2)
            continue
        act = set(J["combos"][name]["on"])
        am.plot([0.5, 2.5], [yc, yc], color=FAINT, lw=1.0, zorder=1)
        for c, g in enumerate(GROUPS):
            am.scatter([c + 0.5], [yc], s=58, zorder=2, linewidths=1.2,
                       facecolor=INK if g in act else "white", edgecolor=INK if g in act else FAINT)
    am.text(-0.2, y_rows[0] + img_h / 2, "No fit", ha="right", va="center", fontsize=9, color=MUTED)
    am.text(-0.2, y_rows[len(path) - 1] + img_h / 2, "Final fit", ha="right", va="center", fontsize=9.5,
            fontweight="bold", color=INK)
    am.text(-0.2, y_rows[-1] + img_h / 2, "Bmad", ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)

    for j, q in enumerate(show):
        real = C[f"real_{j}"]
        vmax = float(np.percentile(real, 99.7))
        x = x_img + j * (img_w + gap_x)
        fig.text(fx(x + img_w / 2), fy(y_obj + img_h + 0.36), q["run"], ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=RUN_COLORS[j])
        fig.text(fx(x + img_w / 2), fy(y_obj + img_h + 0.10),
                 f"laser delay setting {q['separation_ps']:g} ps\nL2 scan {q['scan_deg']:+.2f}°, fitted step",
                 ha="center", va="bottom", fontsize=7.6, color=MUTED, linespacing=1.15)
        panels = [(y_obj, real, None)] + [(y_rows[k], C[f"{name}_{j}"], q["tv"][name]) for k, name in enumerate(rows)]
        for yb, im, err in panels:
            ax = fig.add_axes([fx(x), fy(yb), fx(img_w), fy(img_h)])
            ax.imshow(im, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax, interpolation="antialiased")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if err is not None:
                ax.text(0.965, 0.07, f"TV {err:.2f}", color="white", fontsize=7.4, ha="right", va="bottom",
                        transform=ax.transAxes, fontweight="bold")

    ad = fig.add_axes([fx(x_dot), fy(y_rows[-1]), fx(w_dot), fy(y_rows[0] + img_h - y_rows[-1])])
    xmax = 1.05 * max(per_run[r]["none"] for r in runs)
    ad.set_ylim(y_rows[-1], y_rows[0] + img_h); ad.set_xlim(0.0, max(1.42, xmax)); ad.set_facecolor("none")
    for sp in ("top", "right", "left"):
        ad.spines[sp].set_visible(False)
    ad.spines["bottom"].set_color(FAINT)
    ad.set_yticks([]); ad.tick_params(axis="x", colors=MUTED, labelsize=8, length=3, color=FAINT)
    ad.set_xticks([0, 0.5, 1.0])
    for xv in (0.5, 1.0):
        ad.axvline(xv, color="#E6E8EC", lw=0.8, zorder=0)
    shown = [q["run"] for q in show]
    for k, name in enumerate(rows):
        yc = y_rows[k] + img_h / 2
        e = np.array([per_run[r][name] for r in runs])
        ad.scatter(e, np.full(len(e), yc), s=16, color="#B8BDC6", edgecolor="none", zorder=2)
        for j, r in enumerate(shown):
            ad.scatter([per_run[r][name]], [yc + 0.11 * (1 - j)], s=46, color=RUN_COLORS[j], edgecolor="white",
                       linewidths=1.4, zorder=3)
        strong = name in (path[-1], "bmad")
        ad.text(e.min() - 0.09, yc, f"{mean(name):.2f}", ha="right", va="center", fontsize=8,
                fontweight="bold" if strong else "normal", color=INK if strong else MUTED)
    ad.set_xlabel("image error (TV)\n0 = identical, 2 = no overlap", fontsize=8, color=MUTED, labelpad=4)
    fig.text(fx(x_dot), fy(y_obj + img_h + 0.36), "Error over all fitted steps", ha="left", va="bottom",
             fontsize=10, fontweight="bold", color=INK)
    fig.text(fx(x_dot), fy(y_obj + img_h + 0.10), "mean over each run's fitted steps;\nnumber = mean over all steps",
             ha="left", va="bottom", fontsize=7.6, color=MUTED, linespacing=1.15)
    for j, r in enumerate(shown):
        yl = y_obj + img_h * (0.84 - 0.22 * j)
        fig.text(fx(x_dot + 0.05), fy(yl), "●", color=RUN_COLORS[j], fontsize=10, va="center")
        fig.text(fx(x_dot + 0.25), fy(yl), r, color=INK, fontsize=8.5, va="center")
    fig.text(fx(x_dot + 0.05), fy(y_obj + img_h * 0.16), "●", color="#B8BDC6", fontsize=7, va="center")
    fig.text(fx(x_dot + 0.25), fy(y_obj + img_h * 0.16), f"the other {len(runs) - len(shown)} runs", color=MUTED, fontsize=8, va="center")
    out = OUT / f"progression_{a.fit}.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("path:", " -> ".join(path), "| mean TV", " ".join(f"{n} {mean(n):.3f}" for n in rows))
    print(f"-> {out}")
    if a.copy:
        shutil.copyfile(out, a.copy)
        print(f"-> {a.copy}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "figure"])
    ap.add_argument("--fit", default="E331_H_long_limits")
    ap.add_argument("--probe", default="s2e_efb_probe_E331_limits")
    ap.add_argument("--copy", default=None, help="also write the PNG here (e.g. a lab-notebook/images path)")
    a = ap.parse_args()
    (render if a.what == "render" else figure)(a)


if __name__ == "__main__":
    main()
