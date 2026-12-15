"""Request parsing and JSON payloads for the web demo (no web framework here, so it is testable)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CROPS
from .demo import assess, true_errors
from .fewshot import RULES, crop_labels

FIELD_SIZES = (300, 600, 1200)
MAX_TAGS = 500


@dataclass(frozen=True)
class Request:
    crop: str
    rule: str
    size: int
    seed: int
    tags: dict[int, bool]  # plant id -> True (crop) / False (weed)


def parse_request(body: dict, n_total: int) -> Request:
    """Validate what the page sent. Raises ValueError with a message fit to show."""
    crop, rule = body.get("crop"), body.get("rule", "nearest")
    if crop not in CROPS:
        raise ValueError(f"crop must be one of {list(CROPS)}")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {list(RULES)}")
    try:
        size, seed = int(body.get("size", 600)), int(body.get("seed", 7))
    except (TypeError, ValueError):
        raise ValueError("size and seed must be whole numbers") from None
    if size not in (*FIELD_SIZES, n_total):
        raise ValueError(f"size must be one of {[*FIELD_SIZES, n_total]}")
    if not 0 <= seed <= 9999:
        raise ValueError("seed must be between 0 and 9999")
    raw = body.get("tags", {})
    if not isinstance(raw, dict) or len(raw) > MAX_TAGS:
        raise ValueError(f"tags must be an object with at most {MAX_TAGS} entries")
    tags: dict[int, bool] = {}
    for key, value in raw.items():
        try:
            i = int(key)
        except (TypeError, ValueError):
            raise ValueError("tag keys must be plant ids") from None
        if not 0 <= i < n_total or value not in ("crop", "weed"):
            raise ValueError("each tag must map a plant id to 'crop' or 'weed'")
        tags[i] = value == "crop"
    return Request(crop, rule, size, seed, tags)


def field_plants(n_total: int, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(sorted plant ids in the field, the same ids in the order the page shows them)."""
    rng = np.random.default_rng(seed)
    field = np.sort(rng.choice(n_total, size=size, replace=False))
    return field, rng.permutation(field)


def assess_payload(E: np.ndarray, req: Request, readiness_model: dict | None,
                   thresholds: pd.DataFrame | None) -> dict:
    """Everything the checks panel shows. Uses no ground truth."""
    field, _ = field_plants(len(E), req.size, req.seed)
    a = assess(E, field, req.tags, req.rule, crop=req.crop,
               readiness_model=readiness_model, thresholds=thresholds, n_suggestions=6)
    out = {"n_crop": a.n_crop, "n_weed": a.n_weed, "ready": a.ready, "advice": a.advice,
           "readiness": a.readiness, "lookalike_threshold": a.lookalike_threshold,
           "predictions": {}, "predicted_crop": 0, "predicted_weed": 0, "suggestions": [],
           "lookalikes": [], "suspicious": [], "unknown": {"count": 0, "plants": []}}
    if not a.ready:
        return out
    pred_crop = a.margin > 0
    order = np.argsort(np.abs(a.margin), kind="stable")[:len(a.suggestions)]
    out |= {
        # 1 = the machine would keep it as crop, 0 = it would treat it as weed
        "predictions": {int(i): int(p) for i, p in zip(a.untagged, pred_crop)},
        "predicted_crop": int(pred_crop.sum()),
        "predicted_weed": int((~pred_crop).sum()),
        "suggestions": [{"id": int(a.untagged[o]), "leans": "crop" if a.margin[o] > 0 else "weed"}
                        for o in order],
        "lookalikes": [{"crop": c, "weed": w, "similarity": round(s, 3)}
                       for c, w, s in a.lookalikes[:4]],
        "suspicious": [{"id": i, "tagged": "crop" if req.tags[i] else "weed"}
                       for i, _ in a.suspicious_tags[:6]],
    }
    if a.unknown_groups:
        out["unknown"] = {"count": int(sum(len(g) for g in a.unknown_groups)),
                          "plants": [int(i) for i in a.unknown_groups[0][:6]]}
    return out


def truth_payload(E: np.ndarray, species: np.ndarray, req: Request) -> dict:
    """The answer key: real error rates for these tags. Demo only; needs the true species."""
    field, _ = field_plants(len(E), req.size, req.seed)
    a = assess(E, field, req.tags, req.rule)
    y = crop_labels(species, req.crop)
    errs = true_errors(a, y)
    if errs is None:
        return {"ready": False}
    pred = a.margin > 0
    y_left = y[a.untagged]
    table = (pd.DataFrame({"species": species[a.untagged], "as_crop": pred})
             .groupby("species")["as_crop"].agg(["size", "mean"]))
    tagged = pd.Series(species[list(req.tags)]).value_counts() if req.tags else pd.Series(dtype=int)
    rows = [{"species": s, "is_crop": s == req.crop, "plants": int(r["size"]),
             "share_as_crop": round(float(r["mean"]), 4), "tags": int(tagged.get(s, 0))}
            for s, r in table.sort_values("size", ascending=False).iterrows()]
    return {"ready": True, "crop_kill": round(errs[0], 4), "weed_miss": round(errs[1], 4),
            "crop_killed": int((~pred[y_left]).sum()), "crop_total": int(y_left.sum()),
            "weeds_missed": int(pred[~y_left].sum()), "weed_total": int((~y_left).sum()),
            "species": rows}
