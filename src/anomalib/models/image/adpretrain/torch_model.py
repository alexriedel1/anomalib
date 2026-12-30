# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Feature extractor of ADPretrain: projected residuals of DINOv2 patch features.

1. DINOv2 ViT-B/14 with registers (frozen): patch tokens after blocks 6, 9 and 12, without the final norm.
2. Residual: each patch minus its most similar patch (cosine) of a reference bank of good patches.
3. Projector: one pretrained network per block, trained once and the same for every product.

:class:`~anomalib.models.image.patchcore.torch_model.PatchcoreModel` does everything after that.
"""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from anomalib.models.components import DynamicBufferMixin
from anomalib.models.image.place_core.components import ResidualProjector

BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"
BLOCKS = {"l2": 6, "l3": 9, "l4": 12}  # level: number of the ViT block, counted from 1
FEATURE_DIM = 768
PATCH_SIZE = 14


class ADPretrainFeatureExtractor(DynamicBufferMixin, nn.Module):
    """Images (B, 3, H, W) to projected residuals ``{level: (B, 768, H / 14, W / 14)}``.

    Args:
        projector_path (str | Path | None): Weights of the projector. ``None`` leaves the projector untrained, which is
            only useful if a state dict is loaded afterwards. Defaults to ``None``.
        pre_trained (bool): Whether to load the pretrained DINOv2 weights. Defaults to ``True``.
        max_reference (int): Largest number of good patches per level in the reference bank. Defaults to ``16384``.
        chunk_size (int): Number of reference patches compared at once. Defaults to ``4096``.
    """

    def __init__(
        self,
        projector_path: str | Path | None = None,
        pre_trained: bool = True,
        max_reference: int = 16384,
        chunk_size: int = 4096,
    ) -> None:
        super().__init__()
        self.layers = tuple(BLOCKS)
        self.max_reference = max_reference
        self.chunk_size = chunk_size
        self.vit = timm.create_model(BACKBONE, pretrained=pre_trained, dynamic_img_size=True)
        self.projector = nn.ModuleDict({level: ResidualProjector(FEATURE_DIM) for level in BLOCKS})
        if projector_path is not None:
            self.load_projector(projector_path)
        for level in BLOCKS:
            self.register_buffer(f"reference_{level}", torch.empty(0, FEATURE_DIM))
            self.register_buffer(f"reference_source_{level}", torch.empty(0, dtype=torch.long))
        # Number of the training image per batch entry. None at inference: then the whole bank is searched.
        self.query_sources: torch.Tensor | None = None
        self.eval().requires_grad_(requires_grad=False)

    def load_projector(self, path: str | Path) -> None:
        """Load the projector weights.

        Args:
            path (str | Path): File with the state dict under the key ``"projectors"``.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not Path(path).is_file():
            msg = f"ADPretrain projector weights not found: {Path(path).resolve()}."
            raise FileNotFoundError(msg)
        state = torch.load(path, map_location="cpu", weights_only=True)["projectors"]
        self.projector.load_state_dict({key.replace("_proj.", ".", 1): value.float() for key, value in state.items()})

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Get the DINOv2 features (B, C, H / 14, W / 14) per level, cut to a multiple of 14 pixels."""
        height, width = (size // PATCH_SIZE * PATCH_SIZE for size in images.shape[-2:])
        features = self.vit.forward_intermediates(
            images[..., :height, :width].to(self.vit.patch_embed.proj.weight.dtype),
            indices=[block - 1 for block in BLOCKS.values()],
            norm=False,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        dtype = next(self.projector.parameters()).dtype
        return {level: feature.to(dtype) for level, feature in zip(BLOCKS, features, strict=True)}

    @torch.no_grad()
    def set_reference(self, features: dict[str, torch.Tensor], sources: torch.Tensor, seed: int = 42) -> None:
        """Store good patches for the residuals, a random share if there are more than ``max_reference``.

        Args:
            features (dict[str, torch.Tensor]): Features (images, C, H, W) per level.
            sources (torch.Tensor): Number of the training image per entry. Repeated images share a number.
            seed (int): Seed of the random share. Defaults to ``42``.
        """
        for level, feature in features.items():
            patches = feature.permute(0, 2, 3, 1).flatten(0, 2)
            patch_sources = sources.to(patches.device).repeat_interleave(len(patches) // len(sources))
            if len(patches) > self.max_reference:
                generator = torch.Generator().manual_seed(seed)
                keep = torch.randperm(len(patches), generator=generator)[: self.max_reference].to(patches.device)
                patches, patch_sources = patches[keep], patch_sources[keep]
            setattr(self, f"reference_{level}", patches.contiguous())
            setattr(self, f"reference_source_{level}", patch_sources.contiguous())

    @torch.no_grad()
    def residual(self, features: torch.Tensor, level: str) -> torch.Tensor:
        """Subtract from every patch its most similar good patch.

        During training, the patches of the same image are left out of the search, so that the memory bank holds the
        same kind of residuals as at inference.

        Args:
            features (torch.Tensor): Features (B, C, H, W) of one level.
            level (str): Name of the level.

        Raises:
            ValueError: If the reference bank is empty.

        Returns:
            torch.Tensor: Residuals (B, C, H, W).
        """
        reference = getattr(self, f"reference_{level}")
        reference_source = getattr(self, f"reference_source_{level}")
        if len(reference) == 0:
            msg = "The reference bank of ADPretrain is empty. Train the model first."
            raise ValueError(msg)
        has_others = reference_source.unique().numel() > 1
        output = torch.empty_like(features)
        for i, feature in enumerate(features):
            patches = feature.flatten(1).T
            unit_patches = F.normalize(patches.float(), dim=1)
            best = torch.full((len(patches),), -torch.inf, device=patches.device)
            nearest = torch.zeros(len(patches), dtype=torch.long, device=patches.device)
            for start in range(0, len(reference), self.chunk_size):
                chunk = slice(start, start + self.chunk_size)
                similarity = unit_patches @ F.normalize(reference[chunk].float(), dim=1).T
                if self.query_sources is not None and has_others:
                    similarity[:, reference_source[chunk] == self.query_sources[i]] = -torch.inf
                value, index = similarity.max(1)
                nearest = torch.where(value > best, index + start, nearest)
                best = torch.maximum(best, value)
            output[i] = (patches - reference[nearest]).T.reshape(feature.shape)
        return output

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Get the projected residuals per level."""
        return {
            level: self.projector[level](self.residual(feature, level))
            for level, feature in self.encode(images).items()
        }
