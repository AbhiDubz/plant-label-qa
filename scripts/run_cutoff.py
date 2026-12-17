"""Tag-next follow-up: is the gain from "every other tag a crop" just a moved cut-off?

The tag-next run (run_tagnext.py) calls a plant crop when its margin is above
zero. The crop/weed mix of the tags shifts where that cut-off falls, so a
strategy can look better on crop-kill only because it sits at a different
point of the same trade-off. This run repeats the tag-next trials and scores
each strategy at three cut-offs:

  as_is     zero, as in run_tagnext.py
  matched   the cut-off at which the strategy's mean crop-kill equals a common
            target: the crop-kill of "a crop, then a random weed" at zero
            (that strategy keeps zero by definition)
  balanced  the cut-off with the lowest crop-kill + weed-miss

Cut-offs and the target are chosen on calibration trials (--calibration-seed)
and reported on separate evaluation trials (--seed), per crop, classifier and
strategy. Both use the plants' true species, so this asks what a moved cut-off
could do, not what a farmer could set in the field.

The design (strategies, cut-off rules, seeds) was fixed before the first run.
Smoke runs for timing must use --name and other seeds.

Usage: uv run python scripts/run_cutoff.py [--trials 300] [--seed 1111]
Writes results/cutoff/ and results/figures/cutoff_tradeoff_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plant_label_qa import plots
from plant_label_qa.checks.cutoff import (cutoff_for_balanced, cutoff_for_crop_kill, rates_at,
                                          tradeoff)
from plant_label_qa.checks.suggest import ARMS, run_tagging_trial
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR
from plant_label_qa.experiments import load_default, summarise, trial_rng, write_run_json
from plant_label_qa.fewshot import RULES, crop_labels
from plant_label_qa.metrics import mean_ci

REFERENCE = "random_balanced"
CUTOFFS = ("as_is", "matched", "balanced")
KILL_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def collect(E, y, seed, crop, r_i, rule, n_trials, start_k, rounds):
    """Final-round margins of the held-out plants: ({arm: [per trial]}, [labels per trial])."""
    rng = trial_rng(seed, crop, r_i)
    margins = {arm: [] for arm in ARMS}
    labels = []
    for _ in range(n_trials):
        _, _, final = run_tagging_trial(E, y, rng, rule, start_k, rounds, keep_margins=True)
        labels.append(final["y"])
        for arm in ARMS:
            margins[arm].append(final[arm])
    return margins, labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=300, help="per phase (calibration, evaluation)")
    ap.add_argument("--calibration-seed", type=int, default=1010)
    ap.add_argument("--seed", type=int, default=1111, help="evaluation seed")
    ap.add_argument("--start-k", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--name", default="cutoff", help="output folder under results/")
    args = ap.parse_args()
    if args.seed == args.calibration_seed:
        raise SystemExit("calibration and evaluation seeds must differ")

    emb, emb_path = load_default(args.embeddings)
    rows, chosen, curves = [], [], []
    for crop in CROPS:
        y = crop_labels(emb.species, crop)
        for r_i, rule in enumerate(RULES):
            cal_m, cal_y = collect(emb.emb, y, args.calibration_seed, crop, r_i, rule,
                                   args.trials, args.start_k, args.rounds)
            target = float(rates_at(cal_m[REFERENCE], cal_y, 0.0)[0].mean())
            cut = {arm: {"as_is": 0.0,
                         "matched": 0.0 if arm == REFERENCE
                         else cutoff_for_crop_kill(cal_m[arm], cal_y, target),
                         "balanced": cutoff_for_balanced(cal_m[arm], cal_y)} for arm in ARMS}
            del cal_m
            ev_m, ev_y = collect(emb.emb, y, args.seed, crop, r_i, rule,
                                 args.trials, args.start_k, args.rounds)
            for arm in ARMS:
                for kind in CUTOFFS:
                    ck, wm = rates_at(ev_m[arm], ev_y, cut[arm][kind])
                    rows.extend({"crop": crop, "rule": rule, "arm": arm, "cutoff": kind,
                                 "trial": t, "crop_kill": ck[t], "weed_miss": wm[t]}
                                for t in range(args.trials))
                    chosen.append({"crop": crop, "rule": rule, "arm": arm, "cutoff": kind,
                                   "cutoff_value": cut[arm][kind],
                                   "matched_crop_kill_target": target})
                # Evaluation trade-off for the figure: weed-miss at each crop-kill level.
                _, kill, miss = tradeoff(ev_m[arm], ev_y)
                curves.extend({"crop": crop, "rule": rule, "arm": arm, "crop_kill": k,
                               "weed_miss": float(np.interp(k, kill, miss))} for k in KILL_GRID)
            print(f"{crop:<13} {rule:<10} done")

    out = RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "trials.csv.gz", index=False)
    summary = summarise(df, ["crop", "rule", "arm", "cutoff"], ["crop_kill", "weed_miss"])
    summary = summary.merge(pd.DataFrame(chosen), on=["crop", "rule", "arm", "cutoff"])
    summary.to_csv(out / "summary.csv", index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(out / "tradeoff_curves.csv", index=False)

    # Paired differences (same trial, same starting tags): each strategy minus the reference.
    rng = np.random.default_rng(args.seed)
    wide = df.pivot_table(index=["crop", "rule", "cutoff", "trial"], columns="arm",
                          values=["crop_kill", "weed_miss"])
    diffs = []
    for (crop, rule, kind), g in wide.groupby(level=["crop", "rule", "cutoff"]):
        for arm in ARMS:
            if arm == REFERENCE:
                continue
            row = {"crop": crop, "rule": rule, "cutoff": kind,
                   "comparison": f"{arm} - {REFERENCE}", "n_trials": len(g)}
            for col in ("crop_kill", "weed_miss"):
                m, lo, hi = mean_ci((g[(col, arm)] - g[(col, REFERENCE)]).to_numpy(), rng)
                row |= {f"{col}_diff": m, f"{col}_diff_lo": lo, f"{col}_diff_hi": hi}
            diffs.append(row)
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "paired_diff.csv", index=False)
    write_run_json(out, vars(args), emb, emb_path,
                   {"arms": ARMS, "reference_arm": REFERENCE, "cutoffs": CUTOFFS})

    plots.apply_style()
    for rule in RULES:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True)
        for j, crop in enumerate(CROPS):
            ax = axes[j]
            for arm, st in plots.ARM_STYLE.items():
                g = curves[(curves.crop == crop) & (curves.rule == rule) & (curves.arm == arm)]
                ax.plot(g.crop_kill, g.weed_miss, color=st["color"], linestyle=st["linestyle"],
                        label=st["label"])
                s = summary[(summary.crop == crop) & (summary.rule == rule)
                            & (summary.arm == arm) & (summary.cutoff == "as_is")].iloc[0]
                hollow = st["linestyle"] != "-"
                ax.errorbar(s.crop_kill_mean, s.weed_miss_mean,
                            xerr=[[s.crop_kill_mean - s.crop_kill_lo], [s.crop_kill_hi - s.crop_kill_mean]],
                            yerr=[[s.weed_miss_mean - s.weed_miss_lo], [s.weed_miss_hi - s.weed_miss_mean]],
                            color=st["color"], marker=st["marker"], markersize=7, capsize=2,
                            elinewidth=1, markerfacecolor="white" if hollow else st["color"],
                            markeredgecolor=st["color"] if hollow else "white", zorder=3)
            ax.set_title(crop)
            ax.set_xlabel("Crop-kill rate (crop predicted weed)")
            ax.set_xlim(0, 0.6)
            ax.set_ylim(0, 0.6)
            plots.percent_axis(ax, "x")
            plots.percent_axis(ax, "y")
        axes[0].set_ylabel("Weed-miss rate (weed predicted crop)")
        label = plots.RULE_STYLE[rule]["label"]
        plots.header(fig, "Moving the cut-off: each tagging strategy's trade-off after 10 added tags",
                     f"{label.capitalize()} classifier; each line is one strategy as its cut-off moves "
                     f"(lower left is better); mean of {args.trials} trials. Marker = the cut-off at "
                     "zero, with its 95% interval.", axes[0])
        suffix = "" if args.name == "cutoff" else f"_{args.name}"
        plots.save(fig, FIGURES_DIR / f"cutoff_tradeoff_{rule}{suffix}.png")

    pd.set_option("display.width", 220)
    show = summary[summary.arm != "suggested_balanced"]
    print(show[["crop", "rule", "arm", "cutoff", "cutoff_value", "crop_kill_mean", "crop_kill_lo",
                "crop_kill_hi", "weed_miss_mean", "weed_miss_lo", "weed_miss_hi"]]
          .round(3).to_string(index=False))
    print(diffs[diffs.comparison.str.startswith("random -")].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
