"""Shared trial runners and output helpers for the scripts in scripts/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checks.readiness import readiness_features
from .config import CROPS, EMBED_DIR, SPECIES
from .embed import EmbeddingSet, load_embeddings
from .fewshot import RULES, crop_labels, margins, sample_tags
from .metrics import balanced_accuracy, error_rates, mean_ci
from .runinfo import base_metadata, file_sha256

DEFAULT_EMBEDDINGS = EMBED_DIR / "dinov2-small_v2-agml-hf_224.npz"


def load_default(path: Path | None = None) -> tuple[EmbeddingSet, Path]:
    path = path or DEFAULT_EMBEDDINGS
    if not path.exists():
        raise SystemExit(f"Embeddings not found at {path}. Run scripts/embed_dataset.py first.")
    emb = load_embeddings(path)
    if emb.meta.get("is_subset"):
        raise SystemExit(f"{path} is a smoke-run subset; refusing to compute results from it.")
    return emb, path


def trial_rng(seed: int, crop: str, *extra: int) -> np.random.Generator:
    return np.random.default_rng([seed, CROPS.index(crop), *extra])


def run_trials(E: np.ndarray, species: np.ndarray, crop: str, k: int, n_trials: int,
               seed: int, rules=RULES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random-tag trials for one crop and one k (k crop tags + k weed tags).

    Both rules are scored on the same tags. Tagged plants are excluded from
    scoring. Returns (per-trial rows, per-species rows). The per-species table
    gives, for each trial, the share of each species' untagged plants that were
    predicted 'crop' (for the crop itself that is 1 - crop-kill)."""
    y = crop_labels(species, crop)
    rng = trial_rng(seed, crop, k)
    sorted_names = np.sort(np.asarray(SPECIES))
    code = np.searchsorted(sorted_names, species)
    rows, sp_rows = [], []
    for t in range(n_trials):
        tag_idx, tag_y = sample_tags(rng, y, k, k)
        E_tags = E[tag_idx]
        untagged = np.ones(len(y), dtype=bool)
        untagged[tag_idx] = False
        diag = {"max_cross_sim": float((E_tags[tag_y] @ E_tags[~tag_y].T).max()),
                "n_weed_species_tagged": len(set(species[tag_idx[~tag_y]]))}
        S = E_tags[tag_y] @ E_tags[~tag_y].T
        weed_tags = tag_idx[~tag_y]
        diag["lookalike_weed_species"] = species[weed_tags[np.unravel_index(S.argmax(), S.shape)[1]]]
        for rule in rules:
            m = margins(E[untagged], E_tags, tag_y, rule)
            pred = m > 0
            ck, wm = error_rates(pred, y[untagged])
            row = {"crop": crop, "k": k, "rule": rule, "trial": t, "crop_kill": ck,
                   "weed_miss": wm, "balanced_acc": float(balanced_accuracy(ck, wm)), **diag,
                   **unlabeled_features(m)}
            if k >= 2:
                f = readiness_features(E_tags, tag_y, rule)
                row.update({name: f[name] for name in f if name != "max_cross_sim"})
            rows.append(row)
            c = code[untagged]
            share = np.bincount(c, weights=pred, minlength=len(sorted_names)) / np.bincount(
                c, minlength=len(sorted_names))
            sp_rows.extend({"crop": crop, "k": k, "rule": rule, "trial": t,
                            "species": sorted_names[j], "predicted_crop": float(share[j])}
                           for j in range(len(sorted_names)))
    return pd.DataFrame(rows), pd.DataFrame(sp_rows)


def unlabeled_features(margin: np.ndarray, low: float = 0.03) -> dict[str, float]:
    """Label-free diagnostics from the untagged plants: how confident the
    classifier is about them. Uses their margins only, never their true species."""
    a = np.abs(margin)
    return {"unl_mean_abs_margin": float(a.mean()), "unl_low_margin_share": float((a < low).mean())}


def summarise(df: pd.DataFrame, by: list[str], cols: list[str], seed: int = 0) -> pd.DataFrame:
    """Mean and 95% bootstrap interval of each column, per group."""
    rng = np.random.default_rng(seed)
    out = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key)) | {"n_trials": len(g)}
        for c in cols:
            m, lo, hi = mean_ci(g[c].to_numpy(), rng)
            row |= {f"{c}_mean": m, f"{c}_lo": lo, f"{c}_hi": hi}
        out.append(row)
    return pd.DataFrame(out)


def write_run_json(out_dir: Path, args: dict, emb: EmbeddingSet, emb_path: Path,
                   extra: dict | None = None) -> None:
    """Record how the outputs in out_dir were produced."""
    meta = base_metadata(args) | {
        "embeddings_file": emb_path.name,
        "embeddings_sha256": file_sha256(emb_path),
        "dataset_version": emb.meta.get("dataset_version"),
        "dataset_fingerprint": emb.meta.get("dataset_fingerprint"),
        "model_id": emb.meta.get("model_id"),
        "model_revision": emb.meta.get("model_revision"),
        "n_images": int(len(emb.species)),
    } | (extra or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
