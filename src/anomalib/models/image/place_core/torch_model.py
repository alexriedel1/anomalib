# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model of PlaceCore.

Steps for a test image (ImageNet-normalised RGB):

1. The light is matched to the good training images.
2. DINOv2 ViT-B/14 with registers gives patch features after blocks 6, 9 and 12.
3. Residual per level: the patch minus a blend of its 16 most similar good patches. What the good patches can explain is
   removed.
4. A pretrained projector per level turns the residuals into features in which defects lie far from good patches.
5. The distance to the nearest entry of the memory bank is the basic score of a patch, as in PatchCore.
6. Colour check: the patch is compared in colour with the same place on the 3 most similar good images. The score is
   raised only if the difference is above ``colour_limit``.
"""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin, KCenterGreedy
from anomalib.models.image.patchcore.anomaly_map import AnomalyMapGenerator
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from .components import ResidualProjector, balance_light, colour_difference, lab_patches, light_statistics

BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"
BLOCKS = {"l2": 6, "l3": 9, "l4": 12}  # feature level -> transformer block, counted from 1
FEATURE_DIM = 768
PATCH_SIZE = 14
NUM_BLEND = 16  # good patches that are blended to explain a patch
BLEND_RIDGE = 0.1
CHUNK_SIZE = 1024


def blend_weights(differences: torch.Tensor, ridge: float) -> torch.Tensor:
    """Get the weights of the blend that comes closest to a patch.

    Args:
        differences (torch.Tensor): Good patches minus the patch (N, K, D).
        ridge (float): Strength of the pull towards equal weights.

    Returns:
        torch.Tensor: Weights (N, K) that sum to 1.
    """
    gram = differences @ differences.transpose(1, 2)
    scale = gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-8)
    size = gram.shape[-1]
    gram = gram + ridge * scale[:, None, None] * torch.eye(size, device=gram.device)
    weights = torch.linalg.solve(gram, torch.ones(len(gram), size, 1, device=gram.device))[..., 0]
    return weights / weights.sum(1, keepdim=True)


class PlaceCoreModel(DynamicBufferMixin, nn.Module):
    """PlaceCore PyTorch model.

    Args:
        projector_path (str | Path | None): Weights of the projector. ``None`` leaves the projector untrained, which is
            only useful if a state dict is loaded afterwards. Defaults to ``None``.
        pre_trained (bool): Whether to load the pretrained DINOv2 weights. Defaults to ``True``.
        even_light (bool): Whether to match the light of every image to the good training images.
            Defaults to ``True``.
        colour_limit (float): Lab distance from which the colour check raises the score. Defaults to ``25.0``.
        max_reference (int): Largest number of good patches per level for the residuals. Defaults to ``16384``.
        max_images (int): Largest number of good images stored for the colour check. Defaults to ``32``.
    """

    def __init__(
        self,
        projector_path: str | Path | None = None,
        pre_trained: bool = True,
        even_light: bool = True,
        colour_limit: float = 25.0,
        max_reference: int = 16384,
        max_images: int = 32,
    ) -> None:
        super().__init__()
        self.even_light = even_light
        self.colour_limit = colour_limit
        self.max_reference = max_reference
        self.max_images = max_images

        self.vit = timm.create_model(BACKBONE, pretrained=pre_trained, dynamic_img_size=True)
        self.projector = nn.ModuleDict({level: ResidualProjector(FEATURE_DIM) for level in BLOCKS})
        if projector_path is not None:
            self.load_projector(projector_path)
        self.eval().requires_grad_(requires_grad=False)

        self.feature_pooler = nn.AvgPool2d(3, 1, 1)
        self.anomaly_map_generator = AnomalyMapGenerator()
        self.embedding_store: list[torch.Tensor] = []

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)
        self.register_buffer("memory_bank", torch.empty(0))
        self.register_buffer("light", torch.empty(0))  # mean brightness and brightness centre of the good images
        self.register_buffer("place_features", torch.empty(0))  # (images, patches, D) for finding the matching place
        self.register_buffer("place_colours", torch.empty(0))  # (images, patches, 3)
        for level in BLOCKS:
            self.register_buffer(f"reference_{level}", torch.empty(0))
            self.register_buffer(f"reference_source_{level}", torch.empty(0, dtype=torch.long))

    def load_projector(self, path: str | Path) -> None:
        """Load the projector weights.

        Args:
            path (str | Path): File with the state dict under the key ``"projectors"``.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not Path(path).is_file():
            msg = (
                f"PlaceCore projector weights not found: {Path(path).resolve()}. They are not downloaded: "
                "copy the file there or pass projector_path."
            )
            raise FileNotFoundError(msg)
        state = torch.load(path, map_location="cpu", weights_only=True)["projectors"]
        for level, projector in self.projector.items():
            prefix = f"{level}_proj."
            projector.load_state_dict({
                k.removeprefix(prefix): v.float() for k, v in state.items() if k.startswith(prefix)
            })

    # Input and features

    def prepare(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Match the light to the good training images.

        Args:
            images (torch.Tensor): ImageNet-normalised RGB images (B, 3, H, W).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Corrected images as ImageNet-normalised and as RGB in [0, 1], cropped to
                whole patches.
        """
        height, width = (side // PATCH_SIZE * PATCH_SIZE for side in images.shape[-2:])
        rgb = (images.float()[..., :height, :width] * self.std + self.mean).clamp(0, 1)
        if self.even_light and self.light.numel():
            rgb = balance_light(rgb, self.light)
        return (rgb - self.mean) / self.std, rgb

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Get the DINOv2 patch features (B, C, H, W) per level in float32."""
        features = self.vit.forward_intermediates(
            images.to(self.vit.patch_embed.proj.weight.dtype),
            indices=[block - 1 for block in BLOCKS.values()],
            norm=False,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        return {level: feature.float() for level, feature in zip(BLOCKS, features, strict=True)}

    @staticmethod
    def describe(features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Join the levels to one unit-length vector per patch, (B, patches, D)."""
        joined = torch.cat([F.normalize(feature, dim=1) for feature in features.values()], 1)
        return joined.flatten(2).transpose(1, 2) / len(features) ** 0.5

    @torch.no_grad()
    def residual(self, features: torch.Tensor, level: str, sources: torch.Tensor | None = None) -> torch.Tensor:
        """Remove from every patch what a blend of similar good patches explains.

        Args:
            features (torch.Tensor): Features (B, C, H, W) of one level.
            level (str): Name of the level.
            sources (torch.Tensor | None): Number of the training image per batch entry. Its own patches are then left
                out of the search. ``None`` at inference.

        Returns:
            torch.Tensor: Residuals (B, C, H, W).
        """
        reference = getattr(self, f"reference_{level}")
        reference_source = getattr(self, f"reference_source_{level}")
        unit_reference = F.normalize(reference, dim=1)
        has_others = reference_source.unique().numel() > 1
        output = torch.empty_like(features)
        for i, feature in enumerate(features):
            patches = feature.flatten(1).T
            similarity = F.normalize(patches, dim=1) @ unit_reference.T
            if sources is not None and has_others:
                similarity = similarity.masked_fill(reference_source == sources[i], -2.0)
            nearest = similarity.topk(min(NUM_BLEND, len(reference)), 1).indices
            differences = reference[nearest] - patches[:, None]
            weights = blend_weights(differences, BLEND_RIDGE)
            output[i] = -(weights[..., None] * differences).sum(1).T.reshape(feature.shape)
        return output

    def embed(self, features: dict[str, torch.Tensor], sources: torch.Tensor | None = None) -> torch.Tensor:
        """Get the projected residuals of all levels as one vector per patch, (B * patches, D)."""
        levels = [
            self.feature_pooler(self.projector[level](self.residual(feature, level, sources)))
            for level, feature in features.items()
        ]
        return PatchcoreModel.reshape_embedding(torch.cat(levels, 1))

    # Setup with good images

    def set_light(self, statistics: torch.Tensor) -> None:
        """Store the average light of the good images.

        Args:
            statistics (torch.Tensor): Light per image (images, 3), see :meth:`measure_light`.
        """
        self.light = statistics.mean(0)

    def measure_light(self, images: torch.Tensor) -> torch.Tensor:
        """Measure the light (B, 3) of ImageNet-normalised images."""
        return light_statistics((images.float() * self.std + self.mean).clamp(0, 1))

    def set_reference(self, features: dict[str, torch.Tensor], sources: torch.Tensor, seed: int = 42) -> None:
        """Store good patches for the residuals, a random share if there are more than ``max_reference``.

        Args:
            features (dict[str, torch.Tensor]): Features (images, C, H, W) per level.
            sources (torch.Tensor): Number of the training image per entry. Repeated images share a number.
            seed (int): Seed of the random share. Defaults to ``42``.
        """
        for level, feature in features.items():
            patches = PatchcoreModel.reshape_embedding(feature)
            patch_sources = sources.repeat_interleave(len(patches) // len(sources))
            if len(patches) > self.max_reference:
                generator = torch.Generator().manual_seed(seed)
                keep = torch.randperm(len(patches), generator=generator)[: self.max_reference].to(patches.device)
                patches, patch_sources = patches[keep], patch_sources[keep]
            setattr(self, f"reference_{level}", patches.contiguous())
            setattr(self, f"reference_source_{level}", patch_sources.contiguous())

    def set_places(self, features: torch.Tensor, colours: torch.Tensor) -> None:
        """Store the good images for the colour check.

        Args:
            features (torch.Tensor): Unit-length features (images, patches, D), see :meth:`describe`.
            colours (torch.Tensor): Lab colours (images, patches, 3).
        """
        self.place_features, self.place_colours = features, colours

    def collect(self, images: torch.Tensor, sources: torch.Tensor) -> None:
        """Compute and keep the embeddings of a training batch for :meth:`subsample_embedding`."""
        self.embedding_store.append(self.embed(self.encode(self.prepare(images)[0]), sources))

    def subsample_embedding(self, sampling_ratio: float) -> None:
        """Fill the memory bank with a coreset of the collected embeddings.

        Args:
            sampling_ratio (float): Share of the embeddings to keep.

        Raises:
            ValueError: If nothing was collected.
        """
        if not self.embedding_store:
            msg = "Embedding store is empty. Cannot perform coreset selection."
            raise ValueError(msg)
        embedding = torch.vstack(self.embedding_store)
        self.embedding_store.clear()
        self.memory_bank = KCenterGreedy(embedding=embedding, sampling_ratio=sampling_ratio).sample_coreset()

    # Inference

    def nearest_distance(self, embedding: torch.Tensor) -> torch.Tensor:
        """Get the distance (N,) of every embedding to the closest entry of the memory bank."""
        return torch.cat([
            PatchcoreModel.euclidean_dist(chunk, self.memory_bank).amin(1) for chunk in embedding.split(CHUNK_SIZE)
        ])

    def score_patches(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every patch.

        Args:
            images (torch.Tensor): ImageNet-normalised RGB images (B, 3, H, W).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Basic score, and factor from the colour check (1 = nothing noticed), both
                of shape (B, patches vertically, patches horizontally). Their product is the patch score.
        """
        prepared, rgb = self.prepare(images)
        grid = (prepared.shape[-2] // PATCH_SIZE, prepared.shape[-1] // PATCH_SIZE)
        features = self.encode(prepared)
        basic = self.nearest_distance(self.embed(features)).reshape(-1, *grid)
        colour = torch.stack([
            colour_difference(feature, lab, self.place_features, self.place_colours, grid)
            for feature, lab in zip(self.describe(features), lab_patches(rgb, PATCH_SIZE), strict=True)
        ]).reshape(basic.shape)
        return basic, 1 + (colour / self.colour_limit - 1).clamp_min(0)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> InferenceBatch:
        """Get anomaly maps and scores.

        Args:
            images (torch.Tensor): ImageNet-normalised RGB images (B, 3, H, W).

        Returns:
            InferenceBatch: Anomaly maps (B, 1, H, W), and the score of the worst patch per image (B,).

        Raises:
            ValueError: If the model has not been fitted.
        """
        if self.memory_bank.numel() == 0:
            msg = "Memory bank is empty. Cannot provide anomaly scores"
            raise ValueError(msg)
        basic, factor = self.score_patches(images)
        scores = basic * factor
        return InferenceBatch(
            pred_score=scores.flatten(1).amax(1),
            anomaly_map=self.anomaly_map_generator(scores[:, None], images.shape[-2:]),
        )
