"""Moving the crop/weed cut-off: a plant is called crop when its margin is above the cut-off.

The classifier's default cut-off is zero. These helpers pick another one from
calibration trials and score any cut-off on other trials.

Conventions: `margins` and `labels` are lists with one array per trial (the
scored plants of that trial; True = crop). Rates are averaged per trial, the
same way the experiment scripts report them.
"""

from __future__ import annotations

import numpy as np

from ..metrics import error_rates


def rates_at(margins: list[np.ndarray], labels: list[np.ndarray], cutoff: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial (crop-kill, weed-miss) when plants with margin > cutoff are called crop."""
    r = np.array([error_rates(m > cutoff, y) for m, y in zip(margins, labels)])
    return r[:, 0], r[:, 1]


def tradeoff(margins: list[np.ndarray], labels: list[np.ndarray]
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean crop-kill and mean weed-miss at every possible cut-off.

    Returns (cutoffs, crop_kill, weed_miss), cut-offs ascending. Each cut-off is
    one of the observed margins; crop-kill rises and weed-miss falls along it."""
    n_trials = len(margins)
    m = np.concatenate(margins)
    y = np.concatenate(labels).astype(bool)
    # Each plant weighs 1 / (trials x plants of its class in its trial), so a
    # cumulative sum of weights is a mean of per-trial rates.
    w_crop = np.concatenate([yt / (n_trials * yt.sum()) for yt in labels])
    w_weed = np.concatenate([~yt / (n_trials * (~yt).sum()) for yt in labels])
    order = np.argsort(m, kind="stable")
    m, y = m[order], y[order]
    kill = np.cumsum(w_crop[order])            # crop plants with margin <= cut-off
    miss = 1.0 - np.cumsum(w_weed[order])      # weed plants with margin > cut-off
    last = np.append(m[1:] != m[:-1], True)    # one entry per distinct margin
    return m[last], kill[last], np.clip(miss[last], 0.0, 1.0)


def cutoff_for_crop_kill(margins: list[np.ndarray], labels: list[np.ndarray],
                         target: float) -> float:
    """The cut-off whose mean crop-kill on these trials is closest to `target`."""
    c, kill, _ = tradeoff(margins, labels)
    return float(c[np.argmin(np.abs(kill - target))])


def cutoff_for_balanced(margins: list[np.ndarray], labels: list[np.ndarray]) -> float:
    """The cut-off with the lowest mean crop-kill + mean weed-miss on these trials
    (that is, the highest balanced accuracy)."""
    c, kill, miss = tradeoff(margins, labels)
    return float(c[np.argmin(kill + miss)])
