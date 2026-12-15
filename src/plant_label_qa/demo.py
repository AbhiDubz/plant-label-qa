"""Everything the demo app shows, computed from a tag set (no Streamlit here)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .checks.lookalike import lookalike_pairs
from .checks.novelty import find_unknown_groups
from .checks.readiness import loo_margins, readiness_features
from .config import RESULTS_DIR
from .fewshot import margins
from .metrics import error_rates


@dataclass
class Assessment:
    n_crop: int
    n_weed: int
    ready: bool                          # at least one tag per class
    margin: np.ndarray | None = None     # per untagged field plant
    untagged: np.ndarray | None = None   # their indices into E
    suggestions: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    lookalikes: list[tuple[int, int, float]] = field(default_factory=list)  # (crop idx, weed idx, sim)
    lookalike_threshold: float | None = None
    suspicious_tags: list[tuple[int, float]] = field(default_factory=list)  # (idx, loo margin)
    readiness: float | None = None       # predicted balanced accuracy, 0..1
    unknown_groups: list[np.ndarray] = field(default_factory=list)          # indices into E
    advice: list[str] = field(default_factory=list)


def load_readiness_model(rule: str, name: str = "tags only",
                         path: Path = RESULTS_DIR / "readiness" / "model.json") -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())[rule][name]


def load_lookalike_thresholds(path: Path = RESULTS_DIR / "lookalike" / "thresholds.csv"
                              ) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def pick_threshold(thresholds: pd.DataFrame | None, crop: str, k: float) -> float | None:
    """The calibrated look-alike threshold for the nearest tested tag count."""
    if thresholds is None:
        return None
    t = thresholds[thresholds.crop == crop]
    if t.empty:
        return None
    return float(t.iloc[(t.k - k).abs().argmin()].threshold)


def predict_readiness(model: dict, feats: dict[str, float], k: float) -> float:
    x = [np.log2(k) if f == "log2_k" else feats[f] for f in model["features"]]
    return float(np.clip(np.dot(model["coef"], x) + model["intercept"], 0, 1))


def assess(E: np.ndarray, field_idx: np.ndarray, tags: dict[int, bool], rule: str,
           crop: str | None = None, readiness_model: dict | None = None,
           thresholds: pd.DataFrame | None = None, n_suggestions: int = 8,
           min_group: int = 10) -> Assessment:
    """Run every check on the current tags. `tags` maps plant index -> True (crop) / False (weed)."""
    tag_idx = np.fromiter(tags.keys(), dtype=int, count=len(tags))
    tag_y = np.fromiter(tags.values(), dtype=bool, count=len(tags))
    n_crop, n_weed = int(tag_y.sum()), int((~tag_y).sum())
    a = Assessment(n_crop=n_crop, n_weed=n_weed, ready=n_crop >= 1 and n_weed >= 1)
    if not a.ready:
        a.advice.append("Tag at least one crop plant and one weed to start.")
        return a

    E_tags = E[tag_idx]
    a.untagged = np.setdiff1d(field_idx, tag_idx)
    a.margin = margins(E[a.untagged], E_tags, tag_y, rule)
    a.suggestions = a.untagged[np.argsort(np.abs(a.margin), kind="stable")[:n_suggestions]]

    k = (n_crop + n_weed) / 2
    a.lookalike_threshold = pick_threshold(thresholds, crop, min(n_crop, n_weed)) if crop else None
    if a.lookalike_threshold is not None:
        a.lookalikes = [(int(tag_idx[c]), int(tag_idx[w]), s)
                        for c, w, s in lookalike_pairs(E_tags, tag_y, a.lookalike_threshold)]

    if n_crop >= 2 and n_weed >= 2:
        loo = loo_margins(E_tags, tag_y, rule)
        a.suspicious_tags = sorted(((int(tag_idx[i]), float(loo[i])) for i in np.flatnonzero(loo < 0)),
                                   key=lambda t: t[1])
        if readiness_model is not None:
            a.readiness = predict_readiness(readiness_model, readiness_features(E_tags, tag_y, rule), k)
        if len(tag_idx) >= 6:
            res = find_unknown_groups(E[a.untagged], E_tags, min_size=min_group)
            a.unknown_groups = [a.untagged[g] for g in res.groups]
    else:
        a.advice.append("Tag at least 2 crop plants and 2 weeds to unlock the readiness score.")

    counts = f"You have {_n(n_crop, 'crop tag')} and {_n(n_weed, 'weed tag')}."
    if n_weed >= 2 * n_crop:
        a.advice.append(f"{counts} In our tests, tag sets heavy on weeds killed far more crop. "
                        "Tag more crop plants.")
    elif n_crop >= 2 * n_weed:
        a.advice.append(f"{counts} Tag more weeds, ideally one of each kind you can see.")
    return a


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def true_errors(a: Assessment, y: np.ndarray) -> tuple[float, float] | None:
    """Actual (crop-kill, weed-miss) on the untagged field plants. Demo only: needs ground truth."""
    if not a.ready:
        return None
    return error_rates(a.margin > 0, y[a.untagged])
