"""Unpack the Hugging Face parquet copy of the dataset into species folders.

Source: https://huggingface.co/datasets/Project-AgML/plant_seedlings_aarhus
Each row holds the original image bytes and a class label. The bytes are written
unchanged to data/raw/plant-seedlings/<Species>/<row>.png.

Usage: uv run python -I scripts/unpack_hf_parquet.py --src data/raw/hf-agml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from plant_label_qa.config import RAW_DIR, canonical_species
from plant_label_qa.runinfo import file_sha256

MAGIC = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="folder with the .parquet files")
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    ap.add_argument("--source-revision", default="unknown")
    args = ap.parse_args()

    files = sorted(args.src.glob("*.parquet"))
    if not files:
        print(f"No .parquet files in {args.src}")
        return 1
    if args.out.exists() and any(args.out.iterdir()):
        print(f"{args.out} is not empty; refusing to overwrite.")
        return 1

    row = 0
    counts: dict[str, int] = {}
    for f in files:
        pf = pq.ParquetFile(f)
        names = None
        hf_meta = (pf.schema_arrow.metadata or {}).get(b"huggingface")
        if hf_meta:
            names = json.loads(hf_meta)["info"]["features"]["label"]["names"]
        if names is None:
            print(f"{f.name}: no class names in the parquet metadata")
            return 1
        for batch in pf.iter_batches(batch_size=64, columns=["image", "label"]):
            for image, label in zip(batch.column("image").to_pylist(),
                                    batch.column("label").to_pylist()):
                species = canonical_species(names[label])
                if species is None:
                    print(f"Unknown class {names[label]!r}")
                    return 1
                data = image["bytes"]
                ext = next((e for m, e in MAGIC.items() if data.startswith(m)), None)
                if ext is None:
                    print(f"Row {row}: not a PNG or JPEG")
                    return 1
                d = args.out / species.replace("'", "")
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{row:05d}{ext}").write_bytes(data)
                counts[species] = counts.get(species, 0) + 1
                row += 1

    source = {
        "source": "https://huggingface.co/datasets/Project-AgML/plant_seedlings_aarhus",
        "source_revision": args.source_revision,
        "parquet_sha256": {f.name: file_sha256(f) for f in files},
        "n_images": row,
        "images_per_species": dict(sorted(counts.items())),
    }
    (args.out / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps(source["images_per_species"], indent=1))
    print(f"Wrote {row} images to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
