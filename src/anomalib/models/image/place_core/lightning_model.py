# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PlaceCore: PatchCore on projected residual features, with a colour check at the matching place.

PlaceCore needs only good images and no training by backpropagation. It finds two kinds of defects: patches that look
unlike anything on the good images, and parts of the wrong colour at a place (for example swapped cables).

It works best if the parts always lie in roughly the same place. If they are scattered at random, no place has a right
colour and the colour check raises false alarms.

Example:
    >>> from anomalib.data import Folder
    >>> from anomalib.engine import Engine
    >>> from anomalib.models import PlaceCore

    >>> datamodule = Folder(name="parts", root="./datasets/parts", normal_dir="good")  # doctest: +SKIP
    >>> model = PlaceCore(projector_path="./pre_trained/place_core/projector.pth")  # doctest: +SKIP
    >>> Engine().fit(model=model, datamodule=datamodule)  # doctest: +SKIP

See Also:
    :class:`anomalib.models.image.place_core.torch_model.PlaceCoreModel`: PyTorch model.
"""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import nn
from torchvision.transforms.v2 import Compose, GaussianBlur, Normalize, Resize

from anomalib import LearningType, PrecisionType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule, MemoryBankMixin
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .components import lab_patches
from .torch_model import PATCH_SIZE, PlaceCoreModel

logger = logging.getLogger(__name__)

PROJECTOR_PATH = "./pre_trained/place_core/dinov2_reg4_projector_v4_ep3.pth"


class PlaceCore(MemoryBankMixin, AnomalibModule):
    """PlaceCore Lightning module.

    Args:
        projector_path (str | Path | None): Weights of the projector. They are not downloaded automatically. Ignored if
            ``pre_trained`` is ``False``. Defaults to ``"./pre_trained/place_core/dinov2_reg4_projector_v4_ep3.pth"``.
        pre_trained (bool): Whether to load the pretrained DINOv2 and projector weights. Defaults to ``True``.
        coreset_sampling_ratio (float): Share of the patches kept in the memory bank. Defaults to ``0.1``.
        even_light (bool): Whether to match the light of every image to the good training images.
            Defaults to ``True``.
        colour_limit (float): Lab distance from which the colour check raises the score. Defaults to ``25.0``.
        max_images (int): Largest number of good images stored for the colour check. More images need more memory and
            time per image. Defaults to ``32``.
        precision (str | PrecisionType): ``"float16"`` runs the DINOv2 backbone in bfloat16 and everything after it in
            float32, ``"float32"`` runs everything in float32. Defaults to ``PrecisionType.FLOAT16``.
        pre_processor (PreProcessor | bool): Pre-processor instance or flag. A custom one must end with the ImageNet
            normalisation and must not convert to grey: the colour check needs RGB. Defaults to ``True``.
        post_processor (PostProcessor | bool): Post-processor instance or flag. Defaults to ``True``.
        evaluator (Evaluator | bool): Evaluator instance or flag. Defaults to ``True``.
        visualizer (Visualizer | bool): Visualizer instance or flag. Defaults to ``True``.
    """

    def __init__(
        self,
        projector_path: str | Path | None = PROJECTOR_PATH,
        pre_trained: bool = True,
        coreset_sampling_ratio: float = 0.1,
        even_light: bool = True,
        colour_limit: float = 25.0,
        max_images: int = 32,
        precision: str | PrecisionType = PrecisionType.FLOAT16,
        pre_processor: nn.Module | bool = True,
        post_processor: nn.Module | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        super().__init__(
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        precision = PrecisionType(precision.lower()) if isinstance(precision, str) else precision
        # Checkpoints are loaded with weights_only=True, which accepts neither Path nor PrecisionType objects.
        self.hparams["projector_path"] = None if projector_path is None else str(projector_path)
        self.hparams["precision"] = precision.value

        self.model = PlaceCoreModel(
            projector_path=projector_path if pre_trained else None,
            pre_trained=pre_trained,
            even_light=even_light,
            colour_limit=colour_limit,
            max_images=max_images,
        )
        self.coreset_sampling_ratio = coreset_sampling_ratio

        if precision == PrecisionType.FLOAT16:
            # bfloat16 has the range of float32; float16 overflows on these features.
            self.model.vit.bfloat16()
        elif precision != PrecisionType.FLOAT32:
            msg = (
                f"Unsupported precision type: {precision}. Supported: {PrecisionType.FLOAT16}, {PrecisionType.FLOAT32}."
            )
            raise ValueError(msg)
        self._sources: dict[str, int] = {}

    @classmethod
    def configure_pre_processor(cls, image_size: tuple[int, int] | None = None) -> PreProcessor:
        """Configure the default pre-processor.

        Args:
            image_size (tuple[int, int] | None): Size the images are resized to. Best a multiple of 14, the patch size.
                Defaults to ``(518, 518)``.

        Returns:
            PreProcessor: Resize, slight blur and ImageNet normalisation.
        """
        return PreProcessor(
            transform=Compose([
                Resize(image_size or (518, 518), antialias=True),
                GaussianBlur(3, sigma=1.05),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]),
        )

    def _prepared(self, image: torch.Tensor) -> torch.Tensor:
        """Apply the pre-processor outside of the training loop."""
        image = image.to(self.device)
        transform = getattr(self.pre_processor, "transform", None)
        return transform(image) if transform else image

    def _source(self, paths: list[str]) -> torch.Tensor:
        """Get a number per image path, the same for repeated images."""
        numbers = [self._sources.setdefault(str(path), len(self._sources)) for path in paths]
        return torch.tensor(numbers, dtype=torch.long, device=self.device)

    def _good_images(self) -> Iterator[torch.Tensor]:
        """Get every different training image once, without augmentations."""
        dataset = self.trainer.datamodule.train_data
        augmentations, dataset.augmentations = dataset.augmentations, None
        try:
            paths = dataset.samples["image_path"].tolist()
            for index in sorted({path: i for i, path in reversed(list(enumerate(paths)))}.values()):
                yield self._prepared(dataset[index].image[None])
        finally:
            dataset.augmentations = augmentations

    def on_train_start(self) -> None:
        """Measure the light and store the good patches and images that the memory bank and the colour check need."""
        super().on_train_start()
        self._sources = {}
        if self.model.even_light:
            self.model.set_light(torch.cat([self.model.measure_light(image) for image in self._good_images()]))

        features: dict[str, list[torch.Tensor]] = {}
        sources, place_features, place_colours = [], [], []
        seen: set[int] = set()
        for batch in self.trainer.datamodule.train_dataloader():
            prepared, rgb = self.model.prepare(self._prepared(batch.image))
            encoded = self.model.encode(prepared)
            for level, feature in encoded.items():
                features.setdefault(level, []).append(feature)
            source = self._source(batch.image_path)
            sources.append(source)
            described, colours = self.model.describe(encoded), lab_patches(rgb, PATCH_SIZE)
            for i, number in enumerate(source.tolist()):
                if number not in seen and len(seen) < self.model.max_images:
                    seen.add(number)
                    place_features.append(described[i])
                    place_colours.append(colours[i])
        self.model.set_reference({level: torch.cat(feature) for level, feature in features.items()}, torch.cat(sources))
        self.model.set_places(torch.stack(place_features), torch.stack(place_colours))
        logger.info("PlaceCore stored %d good images for the colour check.", len(seen))

    def training_step(self, batch: Batch, *args, **kwargs) -> torch.Tensor:
        """Collect the embeddings of a batch.

        Args:
            batch (Batch): Batch of good images.
            *args: Additional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            torch.Tensor: Dummy loss for Lightning.
        """
        del args, kwargs
        self.model.collect(batch.image, self._source(batch.image_path))  # type: ignore[attr-defined]
        return torch.tensor(0.0, requires_grad=True, device=self.device)

    def fit(self) -> None:
        """Fill the memory bank."""
        logger.info("Applying core-set subsampling to get the embedding.")
        self.model.subsample_embedding(self.coreset_sampling_ratio)

    def validation_step(self, batch: Batch, *args, **kwargs) -> STEP_OUTPUT:
        """Predict anomaly maps and scores for a batch.

        Args:
            batch (Batch): Batch of images.
            *args: Additional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            STEP_OUTPUT: Batch with predictions.
        """
        del args, kwargs
        return batch.update(**self.model(batch.image)._asdict())

    @staticmethod
    def configure_optimizers() -> None:
        """PlaceCore needs no optimizer."""
        return

    @property
    def trainer_arguments(self) -> dict[str, Any]:
        """Get the trainer arguments: one pass over the training images on one device."""
        return {"gradient_clip_val": 0, "max_epochs": 1, "num_sanity_val_steps": 0, "devices": 1}

    @property
    def learning_type(self) -> LearningType:
        """Get the learning type: only good images are needed."""
        return LearningType.ONE_CLASS

    @staticmethod
    def configure_post_processor() -> PostProcessor:
        """Configure the default post-processor."""
        return PostProcessor()
