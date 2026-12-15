"""Tag sampling and cosine-similarity classifiers: nearest tag and class prototype (step 2).

Conventions used across the project:
- E is an (n, d) array of L2-normalised embeddings, so E @ E.T is cosine similarity.
- y is a boolean array, True = crop, False = weed.
- A tag set is (tag_idx, tag_y): indices into E and their crop/weed labels.
- margin = similarity to crop tags minus similarity to weed tags; predict crop if > 0.
"""

from __future__ import annotations

import numpy as np

RULES = ("nearest", "prototype")


def crop_labels(species: np.ndarray, crop: str) -> np.ndarray:
    """True where the plant is the chosen crop; every other species is a weed."""
    y = np.asarray(species) == crop
    if not y.any():
        raise ValueError(f"no images of crop {crop!r}")
    return y


def sample_tags(rng: np.random.Generator, y: np.ndarray, k_crop: int, k_weed: int,
                candidates: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pick k_crop crop tags and k_weed weed tags uniformly at random.

    Weed tags are drawn from all weeds pooled, so common weed species are tagged
    more often and rare ones may get no tag at all."""
    pool = np.arange(len(y)) if candidates is None else np.asarray(candidates)
    crop_pool, weed_pool = pool[y[pool]], pool[~y[pool]]
    idx = np.concatenate([rng.choice(crop_pool, k_crop, replace=False),
                          rng.choice(weed_pool, k_weed, replace=False)])
    return idx, y[idx]


def class_similarities(E_query: np.ndarray, E_tags: np.ndarray, tag_y: np.ndarray,
                       rule: str) -> tuple[np.ndarray, np.ndarray]:
    """Similarity of each query to the crop tags and to the weed tags."""
    tag_y = np.asarray(tag_y, dtype=bool)
    if not tag_y.any() or tag_y.all():
        raise ValueError("need at least one crop tag and one weed tag")
    if rule == "nearest":
        S = E_query @ E_tags.T
        return S[:, tag_y].max(axis=1), S[:, ~tag_y].max(axis=1)
    if rule == "prototype":
        protos = np.stack([E_tags[tag_y].mean(axis=0), E_tags[~tag_y].mean(axis=0)])
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)
        S = E_query @ protos.T
        return S[:, 0], S[:, 1]
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")


def margins(E_query: np.ndarray, E_tags: np.ndarray, tag_y: np.ndarray, rule: str) -> np.ndarray:
    """Crop similarity minus weed similarity. Positive means 'crop'."""
    s_crop, s_weed = class_similarities(E_query, E_tags, tag_y, rule)
    return s_crop - s_weed
