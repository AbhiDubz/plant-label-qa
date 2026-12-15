"""Few-shot baseline: crop-kill and weed-miss over random tag sets (steps 2 and 3).

For each crop, k crop tags and k weed tags are drawn at random; every other
plant is labelled by cosine similarity. Repeated over many seeded trials.

Usage: uv run python scripts/run_baseline.py [--trials 500] [--seed 0]
Writes results/baseline/ and results/figures/baseline_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plant_label_qa import plots
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR, WEEDS
from plant_label_qa.experiments import load_default, run_trials, summarise, write_run_json
from plant_label_qa.fewshot import RULES

KS = (1, 2, 3, 5, 10, 20)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--species-k", type=int, default=5, help="k used for the per-species chart")
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    out = RESULTS_DIR / "baseline"
    trials, by_species = [], []
    for crop in CROPS:
        for k in KS:
            t, s = run_trials(emb.emb, emb.species, crop, k, args.trials, args.seed)
            trials.append(t)
            by_species.append(s)
            print(f"{crop:<13} k={k:<3} done")
    trials, by_species = pd.concat(trials), pd.concat(by_species)

    summary = summarise(trials, ["crop", "k", "rule"], ["crop_kill", "weed_miss", "balanced_acc"])
    sp_summary = summarise(by_species[by_species.species != by_species.crop],
                           ["crop", "k", "rule", "species"], ["predicted_crop"])
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trials.csv.gz", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    sp_summary.to_csv(out / "weed_miss_by_species.csv", index=False)
    write_run_json(out, vars(args), emb, emb_path, {"ks": KS, "rules": RULES})

    plots.apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey="row")
    x = np.arange(len(KS))
    for j, crop in enumerate(CROPS):
        for i, (col, name) in enumerate([("crop_kill", "Crop-kill rate"), ("weed_miss", "Weed-miss rate")]):
            ax = axes[i, j]
            for rule in RULES:
                g = summary[(summary.crop == crop) & (summary.rule == rule)].set_index("k").loc[list(KS)]
                st = plots.RULE_STYLE[rule]
                plots.band_line(ax, x, g[f"{col}_mean"], g[f"{col}_lo"], g[f"{col}_hi"],
                                st["color"], st["marker"], st["label"])
            ax.set_xticks(x, [str(k) for k in KS])
            plots.percent_axis(ax)
            if i == 0:
                ax.set_title(crop)
            if i == 1:
                ax.set_xlabel("tags per class (k)")
            if j == 0:
                ax.set_ylabel(f"{name}\n" + ("(crop predicted weed)" if i == 0 else "(weed predicted crop)"))
    for i in range(2):
        plots.zero_based(axes[i])
    plots.header(fig, "Baseline: errors fall as more plants are tagged, but stay high",
                 f"Mean of {args.trials} random tag sets per point; band = 95% interval. "
                 "Lines: how plants are classified.", axes[0, 0])
    plots.save(fig, FIGURES_DIR / "baseline_errors_vs_k.png")

    # Which weed species get mistaken for each crop.
    k = args.species_k
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    names = [*WEEDS, *CROPS]  # the same rows in every panel; the crop's own row stays empty
    for j, crop in enumerate(CROPS):
        ax = axes[j]
        for r, rule in enumerate(RULES):
            g = sp_summary[(sp_summary.crop == crop) & (sp_summary.rule == rule)
                           & (sp_summary.k == k)].set_index("species").reindex(names)
            st = plots.RULE_STYLE[rule]
            yy = np.arange(len(names)) + (0.19 if r else -0.19)
            ax.barh(yy, g["predicted_crop_mean"], height=0.34, color=st["color"], label=st["label"])
            ax.errorbar(g["predicted_crop_mean"], yy,
                        xerr=[g["predicted_crop_mean"] - g["predicted_crop_lo"],
                              g["predicted_crop_hi"] - g["predicted_crop_mean"]],
                        fmt="none", ecolor=plots.TEXT, elinewidth=0.9)
        own = names.index(crop)
        ax.text(0.01, own, "(this is the crop)", va="center", fontsize=8.5, color=plots.TEXT_2,
                transform=ax.get_yaxis_transform())
        ax.axhline(len(WEEDS) - 0.5, color=plots.GRID, linewidth=1)
        ax.set_yticks(np.arange(len(names)), [f"{n} (other crop)" if n in CROPS else n for n in names])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        plots.percent_axis(ax, "x")
        ax.set_xlim(left=0)
        ax.set_title(f"Crop: {crop}")
        ax.set_xlabel("share of the species predicted crop")
    plots.header(fig, "Which species get mistaken for the crop",
                 f"k = {k} tags per class; mean of {args.trials} random tag sets; "
                 "black bars = 95% interval. Colours: how plants are classified.", axes[0])
    plots.save(fig, FIGURES_DIR / "baseline_weed_miss_by_species.png")

    pd.set_option("display.width", 200)
    show = summary.copy()
    for c in ("crop_kill", "weed_miss"):
        show[c] = [f"{m:.1%} [{lo:.1%}, {hi:.1%}]" for m, lo, hi in
                   zip(show[f"{c}_mean"], show[f"{c}_lo"], show[f"{c}_hi"])]
    print(show[["crop", "k", "rule", "n_trials", "crop_kill", "weed_miss"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
