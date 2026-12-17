"""Check b: suggest which untagged plants to tag next (least-certain first)."""

from __future__ import annotations

import numpy as np

from ..fewshot import margins
from ..metrics import auroc, error_rates

ARMS = ("suggested_balanced", "hybrid", "random_balanced", "suggested", "random")
METRICS = ("crop_kill", "weed_miss", "auroc")


def suggest_next(E: np.ndarray, tag_idx: np.ndarray, tag_y: np.ndarray,
                 candidates: np.ndarray, rule: str, n: int = 1) -> np.ndarray:
    """The n candidate plants the classifier is least sure about (smallest |margin|)."""
    m = np.abs(margins(E[candidates], E[tag_idx], tag_y, rule))
    return np.asarray(candidates)[np.argsort(m, kind="stable")[:n]]


def run_tagging_trial(E: np.ndarray, y: np.ndarray, rng: np.random.Generator, rule: str,
                      start_k: int = 2, rounds: int = 10, test_fraction: float = 0.5,
                      keep_margins: bool = False):
    """One paired comparison of tagging strategies.

    The plants are split into a pool (where tags come from) and a held-out test
    half (where errors are measured), so no strategy can look better just by
    tagging away the hard plants. All arms start from the same tags and add one
    tag per round, labelled with its true class:
      suggested           the pool plant with the smallest |margin|, whatever it is
      random              a uniformly random pool plant
      random_balanced     a random crop on even rounds, a random weed on odd rounds
      suggested_balanced  crop on even rounds, weed on odd rounds, but the plant is
                          the first one of that class in the least-sure-first list
                          (the farmer scans the list and taps the first crop/weed)
      hybrid              a random crop on even rounds (the farmer taps any crop),
                          the least-sure plant on odd rounds (no scanning)

    Returns (curves, scan_depth). curves maps arm -> array of shape
    (rounds + 1, 3) with (crop-kill, weed-miss, AUROC). scan_depth has one entry per
    round: how many plants of the list the farmer looked at in suggested_balanced.

    With keep_margins=True a third value is returned: a dict with the held-out
    plants' labels under "y" and, per arm, their margins after the last round
    (for scoring cut-offs other than zero). The random draws are the same either way."""
    n = len(y)
    perm = rng.permutation(n)
    test, pool = perm[: int(n * test_fraction)], perm[int(n * test_fraction):]
    start_idx, _ = _sample_start(rng, y, pool, start_k)
    E_test, y_test = E[test], y[test]

    out: dict[str, np.ndarray] = {}
    scan_depth = np.zeros(rounds, dtype=int)
    final: dict[str, np.ndarray] = {"y": y_test}
    for arm in ARMS:
        arm_rng = np.random.default_rng(rng.integers(2**63))
        tags = list(start_idx)
        available = np.ones(n, dtype=bool)
        available[test] = False
        available[tags] = False
        curve = np.empty((rounds + 1, 3))
        for r in range(rounds + 1):
            tag_idx = np.asarray(tags)
            m = margins(E_test, E[tag_idx], y[tag_idx], rule)
            curve[r] = (*error_rates(m > 0, y_test), auroc(m, y_test))
            if r == rounds:
                final[arm] = m
                break
            cand = np.flatnonzero(available)
            if arm == "suggested" or (arm == "hybrid" and r % 2 == 1):
                pick = int(suggest_next(E, tag_idx, y[tag_idx], cand, rule)[0])
            elif arm == "hybrid":
                pick = int(arm_rng.choice(cand[y[cand]]))
            elif arm == "random":
                pick = int(arm_rng.choice(cand))
            elif arm == "random_balanced":
                pick = int(arm_rng.choice(cand[y[cand] == (r % 2 == 0)]))
            else:
                order = np.argsort(np.abs(margins(E[cand], E[tag_idx], y[tag_idx], rule)),
                                   kind="stable")
                first = int(np.argmax(y[cand[order]] == (r % 2 == 0)))
                pick, scan_depth[r] = int(cand[order[first]]), first + 1
            tags.append(pick)
            available[pick] = False
        out[arm] = curve
    if keep_margins:
        return out, scan_depth, final
    return out, scan_depth


def _sample_start(rng, y, pool, k):
    crop_pool, weed_pool = pool[y[pool]], pool[~y[pool]]
    idx = np.concatenate([rng.choice(crop_pool, k, replace=False),
                          rng.choice(weed_pool, k, replace=False)])
    return idx, y[idx]
