"""Validate the downloaded Plant Seedlings images and print per-species counts.

Usage: uv run python scripts/check_dataset.py [--root data/raw/plant-seedlings]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from plant_label_qa.config import CROPS, RAW_DIR, SPECIES
from plant_label_qa.data import build_index


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=RAW_DIR)
    ap.add_argument("--open-all", action="store_true",
                    help="decode every image to catch corrupt files (slower)")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"Not found: {args.root}\nSee README/CLAUDE.md for download steps.")
        return 1

    idx = build_index(args.root)
    counts = idx.counts()
    print(f"Root: {args.root}")
    print(f"{'species':<28}{'role':<6}{'images':>7}")
    for s in SPECIES:
        role = "crop" if s in CROPS else "weed"
        print(f"{s:<28}{role:<6}{counts.get(s, 0):>7}")
    print(f"{'total':<34}{len(idx.paths):>7}")

    ok = True
    missing = [s for s in SPECIES if counts.get(s, 0) == 0]
    if missing:
        ok = False
        print(f"\nMISSING species: {missing}")
    if idx.unmatched_dirs:
        print(f"\nIgnored folders (not one of the 12 species): {idx.unmatched_dirs}")

    to_open = idx.paths if args.open_all else idx.paths[:: max(1, len(idx.paths) // 50)]
    bad = []
    sizes = []
    for p in to_open:
        try:
            with Image.open(p) as im:
                im.load()
                sizes.append(im.size)
        except Exception as e:  # noqa: BLE001 - report any decode failure
            bad.append((p, repr(e)))
    print(f"\nDecoded {len(to_open) - len(bad)}/{len(to_open)} images "
          f"({'all' if args.open_all else 'sample'}).")
    if sizes:
        ws, hs = zip(*sizes)
        print(f"Image size range in checked set: {min(ws)}-{max(ws)} x {min(hs)}-{max(hs)} px")
    if bad:
        ok = False
        for p, e in bad[:10]:
            print(f"  BAD {p}: {e}")

    print("\nOK" if ok else "\nPROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
