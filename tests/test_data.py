from pathlib import Path

from PIL import Image

from plant_label_qa.config import canonical_species
from plant_label_qa.data import build_index


def test_canonical_species_handles_folder_name_variants():
    assert canonical_species("Shepherds Purse") == "Shepherd's Purse"
    assert canonical_species("sugar_beet") == "Sugar beet"
    assert canonical_species("Black-grass") == "Black-grass"
    assert canonical_species("not a plant") is None


def test_build_index_finds_nested_species_folders(tmp_path: Path):
    root = tmp_path / "plant-seedlings" / "nonsegmentedv2"
    for name, n in [("Maize", 2), ("Fat Hen", 3), ("__MACOSX", 1)]:
        d = root / name
        d.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8)).save(d / f"{i}.png")

    idx = build_index(tmp_path / "plant-seedlings")
    assert idx.counts() == {"Fat Hen": 3, "Maize": 2}
    assert idx.unmatched_dirs == ["__MACOSX"]
