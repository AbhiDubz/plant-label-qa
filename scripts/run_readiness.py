"""Check c: can label-free diagnostics predict how well a tag set will work?

Actual quality = balanced accuracy on the untagged plants. Three linear
readiness scores are compared, each fitted on two crops and tested on the third:
  k only            just the number of tags (the control)
  tags only         + leave-one-out margins among the tags, closest crop/weed pair
  tags + unlabeled  + how confident the classifier is on the untagged plants
                    (their margins only; never their true species)
Rank correlation is reported pooled over k and within each k, because a score
that only tracks the number of tags is no better than counting them.

The first run used seed 303. The "k only" control and the "tags + unlabeled"
score were added after seeing it, so the reported run uses a seed that no
design decision looked at.

Usage: uv run python scripts/run_readiness.py [--trials 300] [--seed 909]
Writes results/readiness/ and results/figures/readiness_*.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

from plant_label_qa import plots
from plant_label_qa.checks.readiness import FEATURES
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR
from plant_label_qa.experiments import load_default, run_trials, write_run_json
from plant_label_qa.fewshot import RULES
from plant_label_qa.metrics import mean_ci, spearman_ci

KS = (2, 3, 5, 10, 20)
UNLABELED = ("unl_mean_abs_margin", "unl_low_margin_share")
MODELS = {"k only": ("log2_k",),
          "tags only": (*FEATURES, "log2_k"),
          "tags + unlabeled": (*FEATURES, *UNLABELED, "log2_k")}


def design(df: pd.DataFrame, features) -> np.ndarray:
    return np.column_stack([np.log2(df["k"].to_numpy()) if f == "log2_k" else df[f].to_numpy()
                            for f in features])


def rank_corr(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def same_size_ci(score, actual, k, rng, n_boot: int = 500) -> tuple[float, float, float]:
    """Rank correlation within each k, averaged over k, with a 95% bootstrap interval
    (tag sets are resampled within each k)."""
    groups = [np.flatnonzero(k == v) for v in KS]
    stat = lambda idx: float(np.mean([rank_corr(score[i], actual[i]) for i in idx]))
    boots = [stat([rng.choice(i, len(i)) for i in groups]) for _ in range(n_boot)]
    return (stat(groups), *map(float, np.quantile(boots, [0.025, 0.975])))


def corr_gain_ci(score, control, actual, rng, n_boot: int = 500) -> tuple[float, float, float]:
    """How much higher the score's pooled rank correlation is than the control's, on the
    same tag sets, with a 95% paired bootstrap interval."""
    stat = lambda i: rank_corr(score[i], actual[i]) - rank_corr(control[i], actual[i])
    n = len(actual)
    boots = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
    return (stat(np.arange(n)), *map(float, np.quantile(boots, [0.025, 0.975])))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=300, help="trials per crop and k")
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--figure-model", default="tags only", choices=list(MODELS))
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    df = pd.concat(run_trials(emb.emb, emb.species, crop, k, args.trials, args.seed)[0]
                   for crop in CROPS for k in KS)
    rng = np.random.default_rng(args.seed)

    # 1. Raw rank correlations of each feature with the actual outcomes.
    raw = []
    for (crop, rule), g in df.groupby(["crop", "rule"]):
        for scope, gg in [("all k pooled", g)] + [(f"k={k}", g[g.k == k]) for k in KS]:
            for feat in FEATURES:
                if gg[feat].nunique() < 2:
                    continue
                row = {"crop": crop, "rule": rule, "scope": scope, "feature": feat, "n_trials": len(gg)}
                for target in ("balanced_acc", "crop_kill", "weed_miss"):
                    rho, lo, hi = spearman_ci(gg[feat], gg[target], rng, n_boot=300)
                    row |= {f"{target}_spearman": rho, f"{target}_lo": lo, f"{target}_hi": hi}
                raw.append(row)
    raw = pd.DataFrame(raw)

    # 2. Leave-one-crop-out: fit on two crops, predict the third.
    loco, preds = [], []
    for rule in RULES:
        d = df[df.rule == rule]
        control = {}  # held-out crop -> predictions of the "k only" score
        for name, feats in MODELS.items():
            for held in CROPS:
                train, test = d[d.crop != held], d[d.crop == held]
                model = LinearRegression().fit(design(train, feats), train["balanced_acc"])
                p = np.clip(model.predict(design(test, feats)), 0, 1)
                actual, k = test["balanced_acc"].to_numpy(), test["k"].to_numpy()
                preds.append(test.assign(readiness=p, model=name))
                row = {"rule": rule, "model": name, "held_out_crop": held, "n_trials": len(test),
                       "mean_error": float((p - actual).mean())}

                def add(key, values):
                    row.update(zip((key, f"{key}_lo", f"{key}_hi"), values))

                add("mean_abs_error", mean_ci(np.abs(p - actual), rng))
                add("spearman", spearman_ci(p, actual, rng, n_boot=500))
                if name == "k only":  # one score per k, so nothing to rank within a size
                    control[held] = p
                else:
                    add("gain_over_k_only", corr_gain_ci(p, control[held], actual, rng))
                    add("same_size", same_size_ci(p, actual, k, rng))
                    for v in KS:
                        add(f"spearman_k{v}", spearman_ci(p[k == v], actual[k == v], rng, n_boot=300))
                loco.append(row)
    loco, preds = pd.DataFrame(loco), pd.concat(preds)

    # The models the demo can use: fitted on all three crops.
    models = {}
    for rule in RULES:
        d = df[df.rule == rule]
        models[rule] = {}
        for name, feats in MODELS.items():
            m = LinearRegression().fit(design(d, feats), d["balanced_acc"])
            models[rule][name] = {"features": feats, "coef": m.coef_.tolist(),
                                  "intercept": float(m.intercept_), "target": "balanced accuracy",
                                  "fitted_on": f"{len(d)} trials, all three crops, k in {KS}"}

    out = RESULTS_DIR / "readiness"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv.gz", index=False)
    raw.to_csv(out / "raw_feature_correlations.csv", index=False)
    loco.to_csv(out / "leave_one_crop_out.csv", index=False)
    (out / "model.json").write_text(json.dumps(models, indent=2) + "\n")
    write_run_json(out, vars(args), emb, emb_path, {"ks": KS, "models": MODELS})

    plots.apply_style()
    for rule in RULES:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharex=True, sharey=True)
        shown = preds[(preds.rule == rule) & (preds.model == args.figure_model)]
        lo_lim = float(min(shown["readiness"].min(), shown["balanced_acc"].min())) - 0.01
        for j, crop in enumerate(CROPS):
            ax = axes[j]
            g = preds[(preds.rule == rule) & (preds.crop == crop) & (preds.model == args.figure_model)]
            for k, color in zip(KS, plots.BLUE_RAMP):
                gk = g[g.k == k]
                ax.scatter(gk["readiness"], gk["balanced_acc"], s=9, color=color, alpha=0.55,
                           linewidths=0, label=f"{k} tags per class")
            ax.plot([lo_lim, 1], [lo_lim, 1], color=plots.TEXT_2, linewidth=1, linestyle="--")
            r = loco[(loco.rule == rule) & (loco.held_out_crop == crop)
                     & (loco.model == args.figure_model)].iloc[0]
            ax.set_title(f"{crop}")
            ax.text(0.97, 0.03,
                    f"rank corr., all sizes: {r.spearman:.2f} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}]\n"
                    f"rank corr., same size: {r.same_size:.2f} [{r.same_size_lo:.2f}, {r.same_size_hi:.2f}]\n"
                    f"mean abs. error: {r.mean_abs_error:.1%} "
                    f"[{r.mean_abs_error_lo:.1%}, {r.mean_abs_error_hi:.1%}]",
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=8, color=plots.TEXT,
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2})
            ax.set_xlabel("readiness score (predicted from tags only)")
            ax.grid(axis="x", visible=True)
            plots.percent_axis(ax, "x")
            plots.percent_axis(ax, "y")
            ax.set_xlim(lo_lim, 1.005)
            ax.set_ylim(lo_lim, 1.005)
        axes[0].set_ylabel("actual balanced accuracy\non untagged plants")
        plots.header(fig, "Readiness score vs actual balanced accuracy",
                     f"{plots.RULE_STYLE[rule]['label'].capitalize()} classifier; '{args.figure_model}' "
                     "score fitted on the other two crops; each dot is one random tag set; "
                     "dashed line = perfect.", axes[0])
        for h in fig.legends[0].legend_handles:
            h.set_alpha(1)
            h.set_sizes([36])
        plots.save(fig, FIGURES_DIR / f"readiness_vs_actual_{rule}.png")

    pd.set_option("display.width", 250)
    cols = ["rule", "model", "held_out_crop", "mean_abs_error", "spearman", "gain_over_k_only",
            "gain_over_k_only_lo", "gain_over_k_only_hi", "same_size", "same_size_lo", "same_size_hi"]
    print(loco[cols].round(3).to_string(index=False))
    print(raw[raw.scope.isin(["all k pooled", "k=5"])][
        ["crop", "rule", "scope", "feature", "balanced_acc_spearman", "crop_kill_spearman",
         "weed_miss_spearman"]].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
