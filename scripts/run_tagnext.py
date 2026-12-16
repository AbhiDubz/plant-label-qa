"""Check b: does tagging the suggested (least-sure) plants beat random tagging?

Each trial holds out half the plants for testing, starts every strategy from
the same 2 crop + 2 weed tags, and adds one tag per round for 10 rounds.
Five strategies are compared (see checks/suggest.py). Besides crop-kill and
weed-miss, each round records AUROC, which does not depend on the cut-off.

Seeds 404 and 505 were used for pilot runs while the strategies were being
designed; the reported run uses a seed that no design decision looked at.

Usage: uv run python scripts/run_tagnext.py [--trials 300] [--seed 606]
Writes results/tagnext/ and results/figures/tagnext_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plant_label_qa import plots
from plant_label_qa.checks.suggest import ARMS, METRICS, run_tagging_trial
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR
from plant_label_qa.experiments import load_default, summarise, trial_rng, write_run_json
from plant_label_qa.fewshot import RULES, crop_labels
from plant_label_qa.metrics import mean_ci


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--start-k", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--headline-rule", default="nearest", choices=RULES)
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    rows, depths = [], []
    for crop in CROPS:
        y = crop_labels(emb.species, crop)
        for r_i, rule in enumerate(RULES):
            rng = trial_rng(args.seed, crop, r_i)
            for t in range(args.trials):
                res, depth = run_tagging_trial(emb.emb, y, rng, rule, args.start_k, args.rounds)
                depths.extend({"crop": crop, "rule": rule, "trial": t, "round": rnd + 1,
                               "wanted": "crop" if rnd % 2 == 0 else "weed",
                               "plants_looked_at": int(d)} for rnd, d in enumerate(depth))
                for arm in ARMS:
                    for rnd in range(args.rounds + 1):
                        rows.append({"crop": crop, "rule": rule, "trial": t, "arm": arm,
                                     "round": rnd, **dict(zip(METRICS, res[arm][rnd]))})
            print(f"{crop:<13} {rule:<10} done")
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "tagnext"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv.gz", index=False)
    summary = summarise(df, ["crop", "rule", "arm", "round"], list(METRICS))
    summary.to_csv(out / "summary.csv", index=False)

    # Paired differences at the last round: suggested minus each random arm.
    rng = np.random.default_rng(args.seed)
    last = df[df["round"] == args.rounds].pivot_table(
        index=["crop", "rule", "trial"], columns="arm", values=list(METRICS))
    diffs = []
    for (crop, rule), g in last.groupby(level=["crop", "rule"]):
        for a, b in (("hybrid", "random_balanced"), ("suggested", "random"),
                     ("suggested_balanced", "random_balanced")):
            row = {"crop": crop, "rule": rule, "comparison": f"{a} - {b}",
                   "round": args.rounds, "n_trials": len(g)}
            for col in METRICS:
                d = (g[(col, a)] - g[(col, b)]).to_numpy()
                m, lo, hi = mean_ci(d, rng)
                better = d > 0 if col == "auroc" else d < 0  # higher AUROC, lower error
                row |= {f"{col}_diff": m, f"{col}_diff_lo": lo, f"{col}_diff_hi": hi,
                        f"{col}_share_trials_better": float(better.mean())}
            diffs.append(row)
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "paired_diff_final_round.csv", index=False)
    depths = pd.DataFrame(depths)
    scan = depths.groupby(["crop", "rule", "wanted"])["plants_looked_at"].describe(
        percentiles=[0.5, 0.9]).reset_index()
    # 95% interval on the median, resampling whole trials (a trial's rounds are related).
    scan_rng = np.random.default_rng(args.seed)
    lows, highs = [], []
    for _, s in scan.iterrows():
        g = depths[(depths.crop == s.crop) & (depths.rule == s.rule) & (depths.wanted == s.wanted)]
        m = g.pivot(index="trial", columns="round", values="plants_looked_at").to_numpy()
        boots = [np.median(m[scan_rng.integers(0, len(m), len(m))]) for _ in range(2000)]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        lows.append(lo)
        highs.append(hi)
    scan["median_lo"], scan["median_hi"] = lows, highs
    scan.to_csv(out / "scan_depth.csv", index=False)
    write_run_json(out, vars(args), emb, emb_path, {"arms": ARMS})

    plots.apply_style()
    for rule in RULES:
        fig, axes = plt.subplots(3, 3, figsize=(11, 9.2), sharex=True, sharey="row")
        x = np.arange(args.rounds + 1)
        ylabels = {"crop_kill": "Crop-kill rate\n(crop predicted weed)",
                   "weed_miss": "Weed-miss rate\n(weed predicted crop)",
                   "auroc": "Ranking quality (AUROC)\n(1.0 = crop always ranked above weed)"}
        for j, crop in enumerate(CROPS):
            for i, col in enumerate(METRICS):
                ax = axes[i, j]
                for arm in plots.ARM_STYLE:
                    g = summary[(summary.crop == crop) & (summary.rule == rule)
                                & (summary.arm == arm)].sort_values("round")
                    st = plots.ARM_STYLE[arm]
                    plots.band_line(ax, x, g[f"{col}_mean"], g[f"{col}_lo"], g[f"{col}_hi"],
                                    st["color"], st["marker"], st["label"], st["linestyle"])
                if col != "auroc":
                    plots.percent_axis(ax)
                ax.set_xticks(x[::2])
                if i == 0:
                    ax.set_title(crop)
                if i == 2:
                    ax.set_xlabel("tags added after the first 4")
                if j == 0:
                    ax.set_ylabel(ylabels[col])
        for i in range(2):
            plots.zero_based(axes[i])
        label = plots.RULE_STYLE[rule]["label"]
        plots.header(fig, "Which plant to tag next: least-sure suggestions vs random",
                     f"{label.capitalize()} classifier; measured on a held-out half of the plants; "
                     f"mean of {args.trials} trials; band = 95% interval. Blue = suggested, "
                     "orange = random.", axes[0, 0])
        plots.save(fig, FIGURES_DIR / f"tagnext_{rule}.png")

    pd.set_option("display.width", 220)
    final = summary[summary["round"] == args.rounds][
        ["crop", "rule", "arm", "crop_kill_mean", "weed_miss_mean", "auroc_mean"]]
    print(final.round(3).to_string(index=False))
    print(diffs[["crop", "rule", "comparison", "crop_kill_diff", "weed_miss_diff", "auroc_diff",
                 "auroc_diff_lo", "auroc_diff_hi", "auroc_share_trials_better"]].round(3).to_string(index=False))
    print(scan.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
