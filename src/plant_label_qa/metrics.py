"""Crop-kill and weed-miss rates, plus intervals over trials (step 3)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def error_rates(pred_crop: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(crop-kill rate, weed-miss rate).

    crop-kill = true crop predicted weed / true crop  (the costly error)
    weed-miss = true weed predicted crop / true weed"""
    pred_crop, y = np.asarray(pred_crop, dtype=bool), np.asarray(y, dtype=bool)
    return float((~pred_crop[y]).mean()), float(pred_crop[~y].mean())


def auroc(margin: np.ndarray, y: np.ndarray) -> float:
    """Chance that a random crop plant gets a higher margin than a random weed.

    Unlike the two error rates, this does not depend on where the crop/weed
    cut-off sits, so it shows whether the ranking itself got better."""
    y = np.asarray(y, dtype=bool)
    ranks = stats.rankdata(margin)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(crop_kill, weed_miss):
    return 1.0 - (np.asarray(crop_kill) + np.asarray(weed_miss)) / 2.0


def mean_ci(x, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95
            ) -> tuple[float, float, float]:
    """Mean with a percentile-bootstrap interval over trials."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    boot = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def diff_ci(a, b, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95
            ) -> tuple[float, float, float]:
    """Difference of means (a - b) for two independent groups, bootstrap interval."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    ba = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    bb = b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1)
    lo, hi = np.quantile(ba - bb, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def spearman_ci(x, y, rng: np.random.Generator, n_boot: int = 1000, level: float = 0.95
                ) -> tuple[float, float, float]:
    """Spearman rank correlation with a percentile-bootstrap interval."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho = stats.spearmanr(x, y).statistic
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        boots[b] = stats.spearmanr(x[i], y[i]).statistic
    lo, hi = np.nanquantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(rho), float(lo), float(hi)
