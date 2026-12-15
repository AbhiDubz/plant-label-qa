"""Check c: estimate tag-set quality from the tags alone."""

from __future__ import annotations

import numpy as np

from ..fewshot import margins

FEATURES = ("loo_margin_mean", "loo_margin_min", "loo_accuracy", "max_cross_sim")


def loo_margins(E_tags: np.ndarray, tag_y: np.ndarray, rule: str) -> np.ndarray:
    """Leave-one-out margin of each tag towards its own class.

    Each tag is classified using only the other tags. Positive means the other
    tags would have labelled it correctly. Needs at least 2 tags per class."""
    tag_y = np.asarray(tag_y, dtype=bool)
    if tag_y.sum() < 2 or (~tag_y).sum() < 2:
        raise ValueError("leave-one-out needs at least 2 crop tags and 2 weed tags")
    out = np.empty(len(tag_y))
    keep = np.ones(len(tag_y), dtype=bool)
    for i in range(len(tag_y)):
        keep[i] = False
        m = margins(E_tags[i:i + 1], E_tags[keep], tag_y[keep], rule)[0]
        out[i] = m if tag_y[i] else -m
        keep[i] = True
    return out


def readiness_features(E_tags: np.ndarray, tag_y: np.ndarray, rule: str) -> dict[str, float]:
    """Label-free diagnostics of a tag set. Nothing here looks at untagged plants."""
    tag_y = np.asarray(tag_y, dtype=bool)
    loo = loo_margins(E_tags, tag_y, rule)
    correct = loo > 0
    return {
        "loo_margin_mean": float(loo.mean()),
        "loo_margin_min": float(loo.min()),
        # balanced, so 2 crop tags count as much as 20 weed tags
        "loo_accuracy": float((correct[tag_y].mean() + correct[~tag_y].mean()) / 2),
        "max_cross_sim": float((E_tags[tag_y] @ E_tags[~tag_y].T).max()),
    }
