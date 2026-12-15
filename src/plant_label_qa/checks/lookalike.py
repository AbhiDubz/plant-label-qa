"""Check a: flag crop/weed tag pairs that are too similar."""

from __future__ import annotations

import numpy as np


def cross_similarity(E_tags: np.ndarray, tag_y: np.ndarray) -> np.ndarray:
    """Cosine similarity of every crop tag (rows) to every weed tag (columns)."""
    tag_y = np.asarray(tag_y, dtype=bool)
    return E_tags[tag_y] @ E_tags[~tag_y].T


def max_cross_similarity(E_tags: np.ndarray, tag_y: np.ndarray) -> float:
    """The single most similar crop/weed tag pair."""
    return float(cross_similarity(E_tags, tag_y).max())


def lookalike_pairs(E_tags: np.ndarray, tag_y: np.ndarray, threshold: float
                    ) -> list[tuple[int, int, float]]:
    """Crop/weed tag pairs with similarity above the threshold, most similar first.

    Returns (crop_tag_position, weed_tag_position, similarity); positions index
    into the tag arrays."""
    tag_y = np.asarray(tag_y, dtype=bool)
    crop_pos, weed_pos = np.flatnonzero(tag_y), np.flatnonzero(~tag_y)
    S = cross_similarity(E_tags, tag_y)
    r, c = np.nonzero(S > threshold)
    order = np.argsort(-S[r, c])
    return [(int(crop_pos[r[i]]), int(weed_pos[c[i]]), float(S[r[i], c[i]])) for i in order]
