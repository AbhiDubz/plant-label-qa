"""Check a: do tag sets with a look-alike crop/weed pair do worse?

A tag set is flagged when its most similar crop/weed tag pair is above a
threshold. The threshold (and the quintile edges) come from calibration trials
with one seed; flagged and unflagged sets are compared on separate trials.

Usage: uv run python scripts/run_lookalike.py [--trials 1000]
Writes results/lookalike/ and results/figures/lookalike_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plant_label_qa import plots
from plant_label_qa.config import CROPS, FIGURES_DIR, RESULTS_DIR
from plant_label_qa.experiments import load_default, run_trials, write_run_json
from plant_label_qa.fewshot import RULES
from plant_label_qa.metrics import diff_ci, mean_ci, spearman_ci

KS = (3, 5, 10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--cal-trials", type=int, default=500)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--cal-seed", type=int, default=101)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--flag-quantile", type=float, default=0.8,
                    help="flag sets above this quantile of the calibration similarities")
    ap.add_argument("--figure-k", type=int, default=5)
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    rng = np.random.default_rng(args.seed)
    thresholds, rows, quint, trials_all, flagged_species = [], [], [], [], []
    for crop in CROPS:
        for k in KS:
            cal, _ = run_trials(emb.emb, emb.species, crop, k, args.cal_trials, args.cal_seed)
            ev, _ = run_trials(emb.emb, emb.species, crop, k, args.trials, args.seed)
            cal_sim = cal[cal.rule == RULES[0]]["max_cross_sim"].to_numpy()
            thr = float(np.quantile(cal_sim, args.flag_quantile))
            edges = np.quantile(cal_sim, [0.2, 0.4, 0.6, 0.8])
            thresholds.append({"crop": crop, "k": k, "threshold": thr,
                               **{f"edge_{int(q * 100)}": e for q, e in zip((.2, .4, .6, .8), edges)}})
            ev = ev.assign(flagged=ev["max_cross_sim"] > thr,
                           sim_bin=np.searchsorted(edges, ev["max_cross_sim"]) + 1)
            trials_all.append(ev)
            for rule in RULES:
                g = ev[ev.rule == rule]
                f, u = g[g.flagged], g[~g.flagged]
                row = {"crop": crop, "k": k, "rule": rule, "threshold": thr,
                       "n_flagged": len(f), "n_unflagged": len(u)}
                for col in ("crop_kill", "weed_miss"):
                    fm, flo, fhi = mean_ci(f[col], rng)
                    um, ulo, uhi = mean_ci(u[col], rng)
                    d, dlo, dhi = diff_ci(f[col], u[col], rng)
                    rho, rlo, rhi = spearman_ci(g["max_cross_sim"], g[col], rng, n_boot=500)
                    row |= {f"{col}_flagged": fm, f"{col}_flagged_lo": flo, f"{col}_flagged_hi": fhi,
                            f"{col}_unflagged": um, f"{col}_unflagged_lo": ulo,
                            f"{col}_unflagged_hi": uhi, f"{col}_diff": d, f"{col}_diff_lo": dlo,
                            f"{col}_diff_hi": dhi, f"{col}_spearman": rho,
                            f"{col}_spearman_lo": rlo, f"{col}_spearman_hi": rhi}
                rows.append(row)
                for b, gb in g.groupby("sim_bin"):
                    q = {"crop": crop, "k": k, "rule": rule, "sim_bin": int(b), "n_trials": len(gb)}
                    for col in ("crop_kill", "weed_miss"):
                        m, lo, hi = mean_ci(gb[col], rng)
                        q |= {f"{col}_mean": m, f"{col}_lo": lo, f"{col}_hi": hi}
                    quint.append(q)
            one = ev[ev.rule == RULES[0]]
            share = one[one.flagged]["lookalike_weed_species"].value_counts(normalize=True)
            base = one["lookalike_weed_species"].value_counts(normalize=True)
            for sp in base.index:
                flagged_species.append({"crop": crop, "k": k, "weed_species": sp,
                                        "share_of_flagged_sets": float(share.get(sp, 0.0)),
                                        "share_of_all_sets": float(base[sp])})
            print(f"{crop:<13} k={k:<3} threshold={thr:.3f} flagged={one.flagged.mean():.1%}")

    out = RESULTS_DIR / "lookalike"
    out.mkdir(parents=True, exist_ok=True)
    summary, quint = pd.DataFrame(rows), pd.DataFrame(quint)
    pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False)
    summary.to_csv(out / "flagged_vs_unflagged.csv", index=False)
    quint.to_csv(out / "by_similarity_bin.csv", index=False)
    pd.DataFrame(flagged_species).to_csv(out / "lookalike_weed_species.csv", index=False)
    pd.concat(trials_all).to_csv(out / "eval_trials.csv.gz", index=False)
    write_run_json(out, vars(args), emb, emb_path, {"ks": KS})

    plots.apply_style()
    k = args.figure_k
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey="row")
    for j, crop in enumerate(CROPS):
        for i, (col, name) in enumerate([("crop_kill", "Crop-kill rate"), ("weed_miss", "Weed-miss rate")]):
            ax = axes[i, j]
            for rule in RULES:
                g = quint[(quint.crop == crop) & (quint.k == k) & (quint.rule == rule)].sort_values("sim_bin")
                st = plots.RULE_STYLE[rule]
                plots.band_line(ax, g["sim_bin"], g[f"{col}_mean"], g[f"{col}_lo"], g[f"{col}_hi"],
                                st["color"], st["marker"], st["label"])
            ax.axvspan(4.5, 5.5, color=plots.GRID, alpha=0.5, linewidth=0)
            ax.set_xticks([1, 2, 3, 4, 5], ["1\nleast alike", "2", "3", "4", "5\nflagged"])
            plots.percent_axis(ax)
            if i == 0:
                ax.set_title(crop)
            else:
                ax.set_xlabel("most similar crop/weed tag pair (fifths)")
            if j == 0:
                ax.set_ylabel(f"{name}\n" + ("(crop predicted weed)" if i == 0 else "(weed predicted crop)"))
    for i in range(2):
        plots.zero_based(axes[i])
    plots.header(fig, "Errors by how alike the closest crop tag and weed tag are",
                 f"k = {k} tags per class; {args.trials} random tag sets split into fifths; "
                 "band = 95% interval. Lines: how plants are classified.", axes[0, 0])
    plots.save(fig, FIGURES_DIR / "lookalike_errors_by_similarity.png")

    pd.set_option("display.width", 250)
    cols = ["crop", "k", "rule", "n_flagged", "crop_kill_flagged", "crop_kill_unflagged",
            "crop_kill_diff", "crop_kill_diff_lo", "crop_kill_diff_hi", "weed_miss_flagged",
            "weed_miss_unflagged", "weed_miss_diff", "weed_miss_diff_lo", "weed_miss_diff_hi"]
    print(summary[cols].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
