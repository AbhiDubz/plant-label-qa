"""Bonus: flag groups of untagged plants unlike every tag (a forgotten weed species)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def novelty_scores(E_query: np.ndarray, E_tags: np.ndarray) -> np.ndarray:
    """1 - cosine similarity to the nearest tag. High = unlike every tag."""
    return 1.0 - (E_query @ E_tags.T).max(axis=1)


def tag_novelty_threshold(E_tags: np.ndarray, quantile: float = 0.95) -> float:
    """A threshold set from the tags alone: how far a tag usually is from its
    nearest other tag. Plants further than this from every tag are 'unlike any tag'."""
    S = E_tags @ E_tags.T
    np.fill_diagonal(S, -np.inf)
    return float(np.quantile(1.0 - S.max(axis=1), quantile))


@dataclass
class NoveltyResult:
    scores: np.ndarray          # novelty of every query plant
    threshold: float
    flagged: np.ndarray         # positions (into the query array) above the threshold
    cluster_labels: np.ndarray  # cluster id for each flagged plant
    groups: list[np.ndarray]    # query positions per group, largest first, size >= min_size


def find_unknown_groups(E_query: np.ndarray, E_tags: np.ndarray, quantile: float = 0.95,
                        min_size: int = 10, link_distance: float | None = None
                        ) -> NoveltyResult:
    """Find groups of untagged plants that are unlike every tag and like each other.

    Plants beyond the tag-derived threshold are linked into groups when they are
    as close to each other as tags are to their nearest tag (single linkage on
    cosine distance); groups with at least min_size plants are returned."""
    scores = novelty_scores(E_query, E_tags)
    thr = tag_novelty_threshold(E_tags, quantile)
    flagged = np.flatnonzero(scores > thr)
    if len(flagged) < max(2, min_size):
        return NoveltyResult(scores, thr, flagged, np.zeros(len(flagged), dtype=int), [])
    clus = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="single",
                                   distance_threshold=link_distance if link_distance else thr)
    labels = clus.fit_predict(E_query[flagged])
    ids, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    groups = [flagged[labels == ids[i]] for i in order if counts[i] >= min_size]
    return NoveltyResult(scores, thr, flagged, labels, groups)
