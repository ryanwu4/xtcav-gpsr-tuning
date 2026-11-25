"""One table for the beam-latent test (Ryan 11-22): each run of scripts/stageG_latent_test_chain.sh beside its baseline.

  python scripts/stageG_latent_test_summary.py   -> prints the table (the chain writes it to results/stageG/latent_test/summary.txt)

Columns, drive / witness where two numbers are given:
  6D radius, knobs    radius holding 95 % of a simulated beam's particles in the flow's base space, latent from the
                      knobs alone; median held-out row (3.55 = perfect)                 [stageG_latent_test_score.py]
  6D radius, oracle   the same with the latent inferred from the simulated beam (flows with a latent only)
  slice spread        slice energy spread, simulation over surrogate (1 = no blur; lower = blurred surrogate)
  LPS image           share of the charge in the wrong pixel of a 32 x 32 (z, energy) image, median held-out row
  image vs Bmad       TV distance between surrogate and Bmad XTCAV images, 237 E331 steps  [stageG_stage1_surrogate_images.py]
  spacing .. emit x   errors at XTCAVF on stage 1's held-out rows                          [stageG_stage1_surrogate_score.py]
A run that is not scored yet shows "-".
"""
import json
from pathlib import Path

XG = Path(__file__).resolve().parents[1]
RUNS = [("Incumbent: latent, 148k steps", "with2abc_tw512_long"),
        ("  + 30 epochs, KL weight 1 (control)", "with2abc_tw512_long_kl1"),
        ("  + 30 epochs, KL weight 10", "with2abc_tw512_long_kl10"),
        ("  + 30 epochs, KL weight 100", "with2abc_tw512_long_kl100"),
        ("  + 30 epochs, KL weight 1000", "with2abc_tw512_long_kl1000"),
        ("Latent, 74k steps (sibling)", "with2abc_tw512"),
        ("No latent, 74k steps, from scratch", "with2abc_tw512_nolatent"),
        ("No latent, 148k steps, from scratch", "with2abc_tw512_long_nolatent")]


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def pair(a, b, fmt="{:.2f}"):
    return "-" if a is None or b is None else f"{fmt.format(a)} / {fmt.format(b)}"


def main():
    head = ["run", "6D radius, knobs", "6D radius, oracle", "slice spread", "LPS image", "image vs Bmad", "spacing um", "x offset um",
            "x size %", "bunch length %", "core emit x %"]
    rows = []
    for label, tag in RUNS:
        L = load(XG / f"results/stageG/latent_test/{tag}.json")
        S = load(XG / f"results/stageG/stage1/surrogate/{tag}.json")
        I = load(XG / f"results/stageG/stage1/surrogate/{tag}_images.json")
        r = [label]
        if L:
            d, w = L["drive"], L["witness"]
            r += [pair(d["radius_knobs"]["median"], w["radius_knobs"]["median"]), pair(d["radius_oracle"]["median"], w["radius_oracle"]["median"]),
                  pair(d["slice_spread_ratio"]["median"], w["slice_spread_ratio"]["median"]), pair(d["lps_image_32"]["median"], w["lps_image_32"]["median"])]
        else:
            r += ["-"] * 4
        r.append(f"{I['summary']['tv_sur_bmad']:.3f}" if I else "-")
        if S:
            h = S["sets"]["holdout"]
            pc = lambda q: pair(100 * h[f"drive_{q}"]["rel_rms"], 100 * h[f"witness_{q}"]["rel_rms"], "{:.0f}")
            r += [f"{h['bunch_spacing']['rms']:.1f}", f"{h['x_offset']['rms']:.0f}", pc("sigma_x"), pc("sigma_z"), pc("core_emit_x")]
        else:
            r += ["-"] * 5
        rows.append(r)
    wd = [max(len(str(x[i])) for x in [head] + rows) for i in range(len(head))]
    for x in [head] + rows:
        print("  ".join(str(v).ljust(wd[i]) for i, v in enumerate(x)))


if __name__ == "__main__":
    main()
