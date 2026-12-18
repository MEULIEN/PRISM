"""Frozen image encoders: SigLIP so400m and DINOv3 ViT-L/16.

* SigLIP: pooled image embedding, 1152-d, L2-normalised.
* DINOv3: patch tokens at 448 px (28 x 28 x 1024), single precision. The
  global embedding is the L2-normalised mean patch token; the patch map is
  lifted to the surface voxels (``lifting.py``).

The weights are loaded with ``transformers`` from the Hugging Face Hub or
from a local directory; they are not part of this repository.
"""
from __future__ import annotations

import numpy as np
import torch

SIGLIP_ID = "google/siglip-so400m-patch14-384"
DINOV3_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_SIZE = 448
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageEncoders:
    """SigLIP + DINOv3 feature extractor."""

    def __init__(self, siglip: str = SIGLIP_ID, dinov3: str = DINOV3_ID, device: str | None = None,
                 dino_size: int = DINO_SIZE):
        from transformers import AutoModel, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dino_size = dino_size
        siglip_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.siglip_dtype = siglip_dtype
        self.siglip = AutoModel.from_pretrained(siglip, torch_dtype=siglip_dtype).to(self.device).eval()
        self.siglip_processor = AutoProcessor.from_pretrained(siglip)
        self.dino = AutoModel.from_pretrained(dinov3, torch_dtype=torch.float32).to(self.device).eval()
        self.n_register = getattr(self.dino.config, "num_register_tokens", 0)
        self._mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)

    @torch.no_grad()
    def siglip_embeddings(self, images: list) -> torch.Tensor:
        """L2-normalised pooled SigLIP embeddings, (n_images, 1152)."""
        pixels = self.siglip_processor(images=images, return_tensors="pt")["pixel_values"]
        pooled = self.siglip.vision_model(pixel_values=pixels.to(self.device, self.siglip_dtype)).pooler_output
        return torch.nn.functional.normalize(pooled.float(), dim=-1)

    @torch.no_grad()
    def dino_patch_tokens(self, images: list) -> torch.Tensor:
        """DINOv3 patch tokens, (n_images, n_patches, 1024); bicubic resize, ImageNet normalisation."""
        size = self.dino_size
        array = np.stack([np.asarray(im.resize((size, size), 3), dtype=np.float32) / 255.0 for im in images])
        pixels = ((torch.from_numpy(array).permute(0, 3, 1, 2) - self._mean) / self._std).to(self.device)
        return self.dino(pixel_values=pixels).last_hidden_state.float()[:, 1 + self.n_register:]

    @torch.no_grad()
    def global_embedding(self, images: list) -> np.ndarray:
        """Embedding of a set of images of one object, 2176-d: mean over the
        images of the normalised SigLIP embedding, followed by the mean over
        the images of the normalised mean DINOv3 patch token."""
        siglip = self.siglip_embeddings(images).mean(dim=0)
        dino = torch.nn.functional.normalize(self.dino_patch_tokens(images).mean(dim=1), dim=-1).mean(dim=0)
        return torch.cat([siglip, dino]).cpu().numpy().astype(np.float32)


def photo_embedding(encoders: ImageEncoders, image, max_side: int = 1024) -> np.ndarray:
    """Global embedding (2176-d) of one photograph, reduced to ``max_side`` pixels first."""
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    return encoders.global_embedding([image])
