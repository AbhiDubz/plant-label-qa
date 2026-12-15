"""DINOv2 ViT-S/14 loading and batch embedding on MPS or CPU (pipeline step 1).

Images are embedded once and saved; everything downstream reads the saved file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MODEL_ID = "facebook/dinov2-small"
# Pinned commit of the model repo, so the weights can't change under us.
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
IMAGE_SIZE = 224  # must be a multiple of the 14 px patch size
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """RGB, resize the whole image to a square, ImageNet-normalise.

    Each image is a crop around one plant, so the full image is resized
    (no centre crop) to keep leaf tips at the border."""
    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


class ImageFolderDataset(Dataset):
    def __init__(self, paths: Sequence[Path], image_size: int = IMAGE_SIZE):
        self.paths = list(paths)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return preprocess(im, self.image_size)


def load_model(device: torch.device, model_id: str = MODEL_ID,
               revision: str | None = MODEL_REVISION) -> torch.nn.Module:
    """Load DINOv2 from the Hugging Face hub (downloads ~88 MB on first use)."""
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(model_id, revision=revision, use_safetensors=True)
    return model.eval().to(device)


@dataclass
class RawEmbeddings:
    cls: np.ndarray         # (n, d) final-layer CLS token
    patch_mean: np.ndarray  # (n, d) mean of final-layer patch tokens


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@torch.inference_mode()
def embed_images(model: torch.nn.Module, paths: Sequence[Path], device: torch.device,
                 image_size: int = IMAGE_SIZE, batch_size: int = 64,
                 num_workers: int = 0, progress: bool = False) -> RawEmbeddings:
    """Embed images in the given order. Returns float32 arrays, not normalised."""
    if image_size % 14 != 0:
        raise ValueError(f"image_size must be a multiple of 14, got {image_size}")
    loader = DataLoader(ImageFolderDataset(paths, image_size), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    if progress:
        from tqdm import tqdm
        loader = tqdm(loader, desc=f"embedding on {device.type}", unit="batch")
    cls_out, patch_out = [], []
    for batch in loader:
        tokens = model(pixel_values=batch.to(device)).last_hidden_state  # (b, 1+n, d)
        cls_out.append(tokens[:, 0].float().cpu().numpy())
        patch_out.append(tokens[:, 1:].mean(dim=1).float().cpu().numpy())
    return RawEmbeddings(cls=np.concatenate(cls_out), patch_mean=np.concatenate(patch_out))


@dataclass
class EmbeddingSet:
    emb: np.ndarray         # (n, d) L2-normalised CLS; the default feature downstream
    cls: np.ndarray         # (n, d) raw CLS
    patch_mean: np.ndarray  # (n, d) raw patch mean, kept for ablation
    species: np.ndarray     # (n,) canonical species names
    paths: np.ndarray       # (n,) image paths relative to the dataset root
    meta: dict


def save_embeddings(out: Path, raw: RawEmbeddings, species: Sequence[str],
                    rel_paths: Sequence[str], meta: dict) -> None:
    n = len(species)
    if not (raw.cls.shape[0] == raw.patch_mean.shape[0] == len(rel_paths) == n):
        raise ValueError("embeddings, species and paths have different lengths")
    if not (np.isfinite(raw.cls).all() and np.isfinite(raw.patch_mean).all()):
        raise ValueError("non-finite values in embeddings")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        emb=l2_normalise(raw.cls).astype(np.float32),
        cls=raw.cls.astype(np.float32),
        patch_mean=raw.patch_mean.astype(np.float32),
        species=np.asarray(species, dtype=str),
        paths=np.asarray(rel_paths, dtype=str),
        meta=np.asarray(json.dumps(meta)),
    )


def load_embeddings(path: Path) -> EmbeddingSet:
    with np.load(path, allow_pickle=False) as z:
        return EmbeddingSet(emb=z["emb"], cls=z["cls"], patch_mean=z["patch_mean"],
                            species=z["species"], paths=z["paths"],
                            meta=json.loads(str(z["meta"])))
