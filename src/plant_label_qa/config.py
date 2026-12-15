"""Paths, species list, and crop set."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "plant-seedlings"
EMBED_DIR = DATA_DIR / "embeddings"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Canonical species names (English names from the dataset page).
CROPS: tuple[str, ...] = ("Maize", "Common wheat", "Sugar beet")
WEEDS: tuple[str, ...] = (
    "Black-grass",
    "Charlock",
    "Cleavers",
    "Common Chickweed",
    "Fat Hen",
    "Loose Silky-bent",
    "Scentless Mayweed",
    "Shepherd's Purse",
    "Small-flowered Cranesbill",
)
SPECIES: tuple[str, ...] = CROPS + WEEDS

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def normalise_name(name: str) -> str:
    """Lowercase letters only, so 'Shepherds Purse', "Shepherd's Purse" and
    'shepherds_purse' all match."""
    return re.sub(r"[^a-z]", "", name.lower())


_CANONICAL = {normalise_name(s): s for s in SPECIES}


def canonical_species(folder_name: str) -> str | None:
    """Map a dataset folder name to its canonical species name, or None if it
    is not one of the 12 species."""
    return _CANONICAL.get(normalise_name(folder_name))
