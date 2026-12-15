"""Dataset index: image paths and species labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import IMAGE_EXTENSIONS, RAW_DIR, canonical_species


@dataclass(frozen=True)
class DatasetIndex:
    paths: list[Path]
    species: list[str]
    unmatched_dirs: list[str]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.species:
            out[s] = out.get(s, 0) + 1
        return out


def find_species_root(root: Path) -> Path:
    """Return the directory whose children are the species folders.

    Archives often unzip with an extra wrapper folder (e.g. 'nonsegmentedv2/'
    or Kaggle's 'train/'), so descend until species folders are found."""
    candidates = [root, *sorted(p for p in root.rglob("*") if p.is_dir())]
    for d in candidates:
        children = [c for c in d.iterdir() if c.is_dir()]
        if sum(canonical_species(c.name) is not None for c in children) >= 2:
            return d
    raise FileNotFoundError(f"No species folders found under {root}")


def build_index(root: Path = RAW_DIR) -> DatasetIndex:
    """List every image under the species folders, sorted for determinism."""
    species_root = find_species_root(root)
    paths: list[Path] = []
    species: list[str] = []
    unmatched: list[str] = []
    for d in sorted(c for c in species_root.iterdir() if c.is_dir()):
        name = canonical_species(d.name)
        if name is None:
            unmatched.append(d.name)
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(f)
                species.append(name)
    return DatasetIndex(paths=paths, species=species, unmatched_dirs=unmatched)
