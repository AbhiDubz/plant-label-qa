"""Check a, second test: does the look-alike check catch a mis-tapped tag?

One tag in each set is given the wrong label:
  weed tagged as crop   a crop tag is replaced by a weed plant labelled 'crop'
  crop tagged as weed   a weed tag is replaced by a crop plant labelled 'weed'
The script measures how much damage the wrong tag does, and how often two
label-free checks point at it:
  look-alike  the wrong tag is in the most similar crop/weed tag pair
  leave-one-out  the wrong tag has the lowest leave-one-out margin

Usage: uv run python scripts/run_mistap.py [--trials 500] [--seed 707]
Writes results/mistap/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from plant_label_qa.checks.readiness import loo_margins
from plant_label_qa.config import CROPS, RESULTS_DIR
from plant_label_qa.experiments import load_default, run_trials, trial_rng, write_run_json
from plant_label_qa.fewshot import RULES, crop_labels, margins, sample_tags
from plant_label_qa.metrics import error_rates, mean_ci

KS = (5, 10)
DIRECTIONS = ("weed tagged as crop", "crop tagged as weed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=707)
    ap.add_argument("--cal-trials", type=int, default=500)
    ap.add_argument("--cal-seed", type=int, default=101)
    ap.add_argument("--flag-quantile", type=float, default=0.8)
    args = ap.parse_args()

    emb, emb_path = load_default(args.embeddings)
    E = emb.emb
    rows = []
    for crop in CROPS:
        y = crop_labels(emb.species, crop)
        for k in KS:
            cal, _ = run_trials(E, emb.species, crop, k, args.cal_trials, args.cal_seed,
                                rules=RULES[:1])
            thr = float(np.quantile(cal["max_cross_sim"], args.flag_quantile))
            for d_i, direction in enumerate(DIRECTIONS):
                rng = trial_rng(args.seed, crop, k, d_i)
                for t in range(args.trials):
                    tag_idx, tag_y = sample_tags(rng, y, k, k)
                    free = np.setdiff1d(np.arange(len(y)), tag_idx)
                    if direction == "weed tagged as crop":
                        pos = int(rng.integers(0, k))               # a crop-tag slot
                        wrong = int(rng.choice(free[~y[free]]))     # filled by a weed
                    else:
                        pos = int(k + rng.integers(0, k))           # a weed-tag slot
                        wrong = int(rng.choice(free[y[free]]))      # filled by a crop
                    bad_idx = tag_idx.copy()
                    bad_idx[pos] = wrong
                    scored = np.ones(len(y), dtype=bool)
                    scored[tag_idx] = False
                    scored[wrong] = False

                    S = E[bad_idx[tag_y]] @ E[bad_idx[~tag_y]].T
                    r, c = np.unravel_index(S.argmax(), S.shape)
                    top_pair = {int(np.flatnonzero(tag_y)[r]), int(np.flatnonzero(~tag_y)[c])}
                    S_clean = E[tag_idx[tag_y]] @ E[tag_idx[~tag_y]].T
                    row = {"crop": crop, "k": k, "direction": direction, "trial": t,
                           "lookalike_points_at_wrong_tag": pos in top_pair,
                           "set_flagged": float(S.max()) > thr,
                           "clean_set_flagged": float(S_clean.max()) > thr}
                    for rule in RULES:
                        loo = loo_margins(E[bad_idx], tag_y, rule)
                        ck0, wm0 = error_rates(margins(E[scored], E[tag_idx], tag_y, rule) > 0, y[scored])
                        ck1, wm1 = error_rates(margins(E[scored], E[bad_idx], tag_y, rule) > 0, y[scored])
                        others = np.delete(loo, pos)
                        row |= {f"{rule}_crop_kill_clean": ck0, f"{rule}_crop_kill_wrong": ck1,
                                f"{rule}_weed_miss_clean": wm0, f"{rule}_weed_miss_wrong": wm1,
                                f"{rule}_loo_points_at_wrong_tag": bool(loo.argmin() == pos),
                                f"{rule}_loo_wrong_tag_negative": bool(loo[pos] < 0),
                                f"{rule}_loo_correct_tags_negative": float((others < 0).mean())}
                    rows.append(row)
            print(f"{crop:<13} k={k:<3} done")
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(args.seed)
    summary = []
    for (crop, k, direction), g in df.groupby(["crop", "k", "direction"], sort=False):
        row = {"crop": crop, "k": k, "direction": direction, "n_trials": len(g)}
        for col in ("lookalike_points_at_wrong_tag", "set_flagged", "clean_set_flagged"):
            m, lo, hi = mean_ci(g[col].astype(float), rng)
            row |= {col: m, f"{col}_lo": lo, f"{col}_hi": hi}
        for rule in RULES:
            for col in ("loo_points_at_wrong_tag", "loo_wrong_tag_negative", "loo_correct_tags_negative"):
                m, lo, hi = mean_ci(g[f"{rule}_{col}"].astype(float), rng)
                row |= {f"{rule}_{col}": m, f"{rule}_{col}_lo": lo, f"{rule}_{col}_hi": hi}
            for err in ("crop_kill", "weed_miss"):
                d = (g[f"{rule}_{err}_wrong"] - g[f"{rule}_{err}_clean"]).to_numpy()
                m, lo, hi = mean_ci(d, rng)
                row |= {f"{rule}_{err}_clean": float(g[f"{rule}_{err}_clean"].mean()),
                        f"{rule}_{err}_wrong": float(g[f"{rule}_{err}_wrong"].mean()),
                        f"{rule}_{err}_change": m, f"{rule}_{err}_change_lo": lo,
                        f"{rule}_{err}_change_hi": hi}
        summary.append(row)
    summary = pd.DataFrame(summary)

    out = RESULTS_DIR / "mistap"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trials.csv.gz", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    write_run_json(out, vars(args), emb, emb_path, {"ks": KS, "directions": DIRECTIONS})

    pd.set_option("display.width", 250)
    print(summary[["crop", "k", "direction", "nearest_crop_kill_change", "nearest_weed_miss_change",
                   "lookalike_points_at_wrong_tag", "set_flagged", "clean_set_flagged",
                   "nearest_loo_points_at_wrong_tag", "nearest_loo_wrong_tag_negative",
                   "nearest_loo_correct_tags_negative"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
