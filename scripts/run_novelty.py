"""Bonus check: can we spot a weed species the farmer never tagged?

Setup per trial: 5 crop tags plus 3 tags of every other species, except one
weed species that gets no tag at all. Untagged plants further from every tag
than tags usually are from each other are flagged, and flagged plants that sit
close together form an 'unknown group' (at least 10 plants).
A control with no species held out measures false alarms.

Usage: uv run python scripts/run_novelty.py [--trials 20] [--seed 808]
Writes results/novelty/ and results/figures/novelty_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plant_label_qa import plots
from plant_label_qa.checks.novelty import find_unknown_groups
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR, SPECIES, WEEDS
from plant_label_qa.experiments import load_default, summarise, trial_rng, write_run_json
from plant_label_qa.metrics import auroc

NONE = "(none held out)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--crop-tags", type=int, default=5)
    ap.add_argument("--tags-per-species", type=int, default=3)
    ap.add_argument("--min-group", type=int, default=10)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--name", default="novelty", help="output folder and figure prefix")
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    E, species = emb.emb, emb.species
    by_species = {s: np.flatnonzero(species == s) for s in SPECIES}
    rows = []
    for crop in CROPS:
        for h_i, held in enumerate([*WEEDS, NONE]):
            rng = trial_rng(args.seed, crop, h_i)
            for t in range(args.trials):
                tags = [rng.choice(by_species[crop], args.crop_tags, replace=False)]
                tags += [rng.choice(by_species[s], args.tags_per_species, replace=False)
                         for s in SPECIES if s not in (crop, held)]
                tags = np.concatenate(tags)
                query = np.setdiff1d(np.arange(len(species)), tags)
                res = find_unknown_groups(E[query], E[tags], args.quantile, args.min_group)
                in_group = np.zeros(len(query), dtype=bool)
                for g in res.groups:
                    in_group[g] = True
                flagged = res.scores > res.threshold
                is_held = species[query] == held
                row = {"crop": crop, "held_out": held, "trial": t, "n_tags": len(tags),
                       "alert": len(res.groups) > 0, "n_groups": len(res.groups),
                       "share_untagged_flagged": float(flagged.mean()),
                       "share_untagged_in_group": float(in_group.mean())}
                if held != NONE:
                    row |= {
                        "auroc": auroc(res.scores, is_held),
                        "held_flagged": float(flagged[is_held].mean()),
                        "known_flagged": float(flagged[~is_held].mean()),
                        "held_in_group": float(in_group[is_held].mean()),
                        "known_in_group": float(in_group[~is_held].mean()),
                        "group_purity": float(is_held[in_group].mean()) if in_group.any() else np.nan,
                        "top_group_purity": float(is_held[res.groups[0]].mean()) if res.groups else np.nan,
                    }
                rows.append(row)
        print(f"{crop:<13} done")
    df = pd.DataFrame(rows)

    out = RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv", index=False)
    held = df[df.held_out != NONE]
    cols = ["alert", "auroc", "held_flagged", "known_flagged", "held_in_group", "known_in_group"]
    summary = summarise(held.assign(alert=held.alert.astype(float)), ["crop", "held_out"], cols)
    purity = held.dropna(subset=["group_purity"]).groupby(["crop", "held_out"])[
        ["group_purity", "top_group_purity"]].mean().reset_index()
    summary = summary.merge(purity, on=["crop", "held_out"], how="left")
    control = df[df.held_out == NONE]
    control_summary = summarise(control.assign(alert=control.alert.astype(float)), ["crop"],
                                ["alert", "share_untagged_flagged", "share_untagged_in_group"])
    overall = summarise(held.assign(alert=held.alert.astype(float)), ["crop"], cols)
    summary.to_csv(out / "by_held_out_species.csv", index=False)
    control_summary.to_csv(out / "control_no_species_held_out.csv", index=False)
    overall.to_csv(out / "overall_by_crop.csv", index=False)
    summarise(held.assign(alert=held.alert.astype(float)), ["held_out"], cols).to_csv(
        out / "by_species_all_crops.csv", index=False)
    write_run_json(out, vars(args), emb, emb_path)

    plots.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    crop_style = dict(zip(CROPS, [(plots.BLUE, "o"), (plots.ORANGE, "s"), (plots.AQUA, "^")]))
    names = list(WEEDS)
    for ax, col, xlabel in [(axes[0], "held_in_group", "share of the untagged species\nthat lands in a flagged group"),
                            (axes[1], "known_in_group", "share of already-tagged species\nwrongly put in a flagged group")]:
        for c_i, crop in enumerate(CROPS):
            g = summary[summary.crop == crop].set_index("held_out").loc[names]
            color, marker = crop_style[crop]
            yy = np.arange(len(names)) + (c_i - 1) * 0.22
            ax.errorbar(g[f"{col}_mean"], yy, xerr=[g[f"{col}_mean"] - g[f"{col}_lo"],
                                                    g[f"{col}_hi"] - g[f"{col}_mean"]],
                        fmt="none", ecolor=color, elinewidth=1.4, alpha=0.6)
            ax.scatter(g[f"{col}_mean"], yy, s=44, color=color, marker=marker, edgecolors="white",
                       linewidths=0.9, zorder=3, label=f"crop: {crop}")
        ax.set_yticks(np.arange(len(names)), names)
        ax.set_xlabel(xlabel)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        plots.percent_axis(ax, "x")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("weed species left untagged")
    axes[0].set_title("Caught: the forgotten species")
    axes[1].set_title("False alarms: species that were tagged")
    plots.header(fig, "Spotting a weed species the farmer never tagged",
                 f"{args.crop_tags} crop tags + {args.tags_per_species} tags of every other species "
                 f"except one weed; mean of {args.trials} trials; bars = 95% interval.", axes[0])
    plots.save(fig, FIGURES_DIR / f"{args.name}_by_species.png")

    pd.set_option("display.width", 250)
    print(summary[["crop", "held_out", "alert_mean", "auroc_mean", "held_flagged_mean",
                   "known_flagged_mean", "held_in_group_mean", "known_in_group_mean",
                   "group_purity"]].round(3).to_string(index=False))
    print(control_summary.round(3).to_string(index=False))
    print(overall[["crop", "alert_mean", "auroc_mean", "held_in_group_mean", "known_in_group_mean"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
