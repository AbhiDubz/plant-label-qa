from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Dinov2Config, Dinov2Model

from plant_label_qa.embed import (embed_images, load_embeddings, preprocess,
                                  save_embeddings)

SIZE = 28  # 2x2 patches: fast, and no weights are downloaded


@pytest.fixture(scope="module")
def tiny_model() -> Dinov2Model:
    torch.manual_seed(0)
    cfg = Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                       image_size=SIZE, patch_size=14)
    return Dinov2Model(cfg).eval()


@pytest.fixture()
def image_paths(tmp_path: Path) -> list[Path]:
    rng = np.random.default_rng(0)
    paths = []
    for i, (mode, size) in enumerate([("RGB", (40, 40)), ("RGBA", (60, 33)),
                                      ("L", (20, 50)), ("RGB", (100, 100)),
                                      ("RGB", (31, 31))]):
        channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
        arr = rng.integers(0, 256, size=(size[1], size[0], channels), dtype=np.uint8)
        p = tmp_path / f"{i}.png"
        Image.fromarray(arr.squeeze(), mode=mode).save(p)
        paths.append(p)
    return paths


def test_preprocess_shape_and_range():
    x = preprocess(Image.new("RGBA", (50, 30), (255, 255, 255, 255)), SIZE)
    assert x.shape == (3, SIZE, SIZE) and x.dtype == torch.float32
    # White pixels map to (1 - mean) / std per channel.
    np.testing.assert_allclose(x[:, 0, 0].numpy(), [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224,
                                                    (1 - 0.406) / 0.225], rtol=1e-5)


def test_embed_images_keeps_order_and_is_batch_invariant(tiny_model, image_paths):
    cpu = torch.device("cpu")
    a = embed_images(tiny_model, image_paths, cpu, image_size=SIZE, batch_size=2)
    b = embed_images(tiny_model, image_paths, cpu, image_size=SIZE, batch_size=5)
    assert a.cls.shape == a.patch_mean.shape == (5, 32)
    assert a.cls.dtype == np.float32
    np.testing.assert_allclose(a.cls, b.cls, atol=1e-5)
    one = embed_images(tiny_model, image_paths[3:4], cpu, image_size=SIZE)
    np.testing.assert_allclose(one.cls[0], a.cls[3], atol=1e-5)
    assert not np.allclose(a.cls[0], a.cls[3])


def test_embed_images_rejects_bad_size(tiny_model, image_paths):
    with pytest.raises(ValueError):
        embed_images(tiny_model, image_paths, torch.device("cpu"), image_size=30)


def test_save_and_load_round_trip(tiny_model, image_paths, tmp_path):
    raw = embed_images(tiny_model, image_paths, torch.device("cpu"), image_size=SIZE)
    species = ["Maize", "Maize", "Fat Hen", "Charlock", "Charlock"]
    rel = [p.name for p in image_paths]
    out = tmp_path / "e.npz"
    save_embeddings(out, raw, species, rel, {"model_id": "tiny"})
    e = load_embeddings(out)
    np.testing.assert_allclose(np.linalg.norm(e.emb, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(e.cls, raw.cls)
    assert list(e.species) == species and list(e.paths) == rel
    assert e.meta == {"model_id": "tiny"}
    with pytest.raises(ValueError):
        save_embeddings(out, raw, species[:-1], rel, {})
