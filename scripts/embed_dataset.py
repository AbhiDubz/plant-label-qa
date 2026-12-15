"""Embed every dataset image once with DINOv2 ViT-S/14 and save the result.

Usage:
  uv run python scripts/embed_dataset.py --dataset-version v2
  uv run python scripts/embed_dataset.py --dataset-version v2 --per-species 5   # quick smoke run

Writes data/embeddings/<name>.npz and a <name>.json sidecar describing the run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from plant_label_qa.config import EMBED_DIR, RAW_DIR, SPECIES
from plant_label_qa.data import build_index, find_species_root
from plant_label_qa.embed import (IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, MODEL_ID,
                                  MODEL_REVISION, embed_images, load_model, pick_device,
                                  save_embeddings)
from plant_label_qa.runinfo import base_metadata, dataset_fingerprint, file_sha256


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-version", required=True, choices=["v2", "v2-agml-hf", "v1-kaggle"],
                    help="which archive is in --root (recorded in the output)")
    ap.add_argument("--root", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=None, help="output .npz path")
    ap.add_argument("--model-id", default=MODEL_ID, help="hub id or local model folder")
    ap.add_argument("--revision", default=MODEL_REVISION,
                    help="model commit; 'none' for a local folder")
    ap.add_argument("--device", default="auto", help="auto, mps or cpu")
    ap.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="extra image-decoding processes; each costs a few seconds "
                         "to start on macOS, so only raise it if decoding is the bottleneck")
    ap.add_argument("--per-species", type=int, default=None,
                    help="only embed the first N images of each species (smoke run)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"Not found: {args.root}. See README.md for download steps.")
        return 1
    species_root = find_species_root(args.root)
    idx = build_index(args.root)
    missing = [s for s in SPECIES if s not in idx.counts()]
    if missing:
        print(f"Missing species folders: {missing}. Run scripts/check_dataset.py.")
        return 1

    paths, species = idx.paths, idx.species
    if args.per_species is not None:
        seen: dict[str, int] = {}
        keep = []
        for i, s in enumerate(species):
            seen[s] = seen.get(s, 0) + 1
            if seen[s] <= args.per_species:
                keep.append(i)
        paths, species = [paths[i] for i in keep], [species[i] for i in keep]

    model_short = Path(args.model_id).name
    smoke = f"_smoke{args.per_species}" if args.per_species is not None else ""
    out = args.out or EMBED_DIR / f"{model_short}_{args.dataset_version}_{args.image_size}{smoke}.npz"
    if out.exists() and not args.overwrite:
        print(f"{out} already exists. Pass --overwrite to replace it.")
        return 1

    device = pick_device(args.device)
    revision = None if args.revision.lower() == "none" else args.revision
    print(f"{len(paths)} images, {len(set(species))} species, device={device}, model={args.model_id}")
    model = load_model(device, args.model_id, revision)

    t0 = time.perf_counter()
    raw = embed_images(model, paths, device, image_size=args.image_size,
                       batch_size=args.batch_size, num_workers=args.num_workers,
                       progress=True)
    seconds = time.perf_counter() - t0

    counts = {s: species.count(s) for s in SPECIES}
    meta = base_metadata(vars(args)) | {
        "model_id": args.model_id,
        "model_revision": revision,
        "feature": "emb = L2-normalised final-layer CLS token; cls and patch_mean are raw",
        "preprocessing": {"resize": f"whole image to {args.image_size}x{args.image_size}, bicubic",
                          "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "device": str(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "dataset_version": args.dataset_version,
        "dataset_fingerprint": dataset_fingerprint(species_root, idx.paths),
        "is_subset": args.per_species is not None,
        "n_images": len(paths),
        "embedding_dim": int(raw.cls.shape[1]),
        "images_per_species": counts,
        "embed_seconds": round(seconds, 1),
    }
    rel_paths = [p.relative_to(species_root).as_posix() for p in paths]
    save_embeddings(out, raw, species, rel_paths, meta)
    sidecar = out.with_suffix(".json")
    sidecar.write_text(json.dumps(meta | {"npz_sha256": file_sha256(out)}, indent=2) + "\n")

    print(f"Saved {raw.cls.shape[0]} x {raw.cls.shape[1]} embeddings to {out} "
          f"in {seconds:.1f}s ({len(paths) / seconds:.0f} images/s)")
    print(f"Run details: {sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
