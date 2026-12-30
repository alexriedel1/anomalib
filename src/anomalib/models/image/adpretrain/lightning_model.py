# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ADPretrain: PatchCore on projected residual features of DINOv2.

Each patch is compared with its most similar good patch. A pretrained projector turns the difference into features in
which defects stand out, and PatchCore scores them. The projector was trained once and works for every product, so only
good images are needed and nothing is trained by backpropagation.

Example:
    >>> from anomalib.data import Folder
    >>> from anomalib.engine import Engine
    >>> from anomalib.models import ADPretrain

    >>> datamodule = Folder(name="parts", root="./datasets/parts", normal_dir="good")  # doctest: +SKIP
    >>> Engine().fit(model=ADPretrain(), datamodule=datamodule)  # doctest: +SKIP

See Also:
    :class:`anomalib.models.image.place_core.lightning_model.PlaceCore`: Successor with a light correction and a colour
    check at the matching place.
"""

import logging
from pathlib import Path

import torch
from torch import nn
from torchvision.transforms.v2 import CenterCrop, Compose, GaussianBlur, Normalize, Resize, Transform

from anomalib import PrecisionType
from anomalib.data import Batch
from anomalib.metrics import Evaluator
from anomalib.models.components import AnomalibModule
from anomalib.models.image.patchcore import Patchcore
from anomalib.post_processing import PostProcessor
from anomalib.pre_processing import PreProcessor
from anomalib.visualization import Visualizer

from .torch_model import BACKBONE, ADPretrainFeatureExtractor

logger = logging.getLogger(__name__)

PROJECTOR_PATH = Path(__file__).parent / "weights" / "dinov2_reg4_adpretrain_v2small_ep2.pth"


class ADPretrain(Patchcore, AnomalibModule):  # AnomalibModule again: get_model only finds its direct subclasses
    """ADPretrain Lightning module.

    Args:
        projector_path (str | Path | None): Weights of the projector. ``None`` uses the weights that come with anomalib.
            Ignored if ``pre_trained`` is ``False``. Defaults to ``None``.
        pre_trained (bool): Whether to load the pretrained DINOv2 and projector weights. Defaults to ``True``.
        coreset_sampling_ratio (float): Share of the patches kept in the memory bank. Defaults to ``0.1``.
        num_neighbors (int): Number of nearest neighbours for the image score. Defaults to ``9``.
        max_reference (int): Largest number of good patches per level for the residuals. Defaults to ``16384``.
        precision (str | PrecisionType): ``"float16"`` runs the whole model in bfloat16, ``"float32"`` in float32.
            Defaults to ``PrecisionType.FLOAT16``.
        pre_processor (PreProcessor | bool): Pre-processor instance or flag. A custom one must end with the ImageNet
            normalisation. Defaults to ``True``.
        post_processor (PostProcessor | bool): Post-processor instance or flag. Defaults to ``True``.
        evaluator (Evaluator | bool): Evaluator instance or flag. Defaults to ``True``.
        visualizer (Visualizer | bool): Visualizer instance or flag. Defaults to ``True``.
    """

    def __init__(
        self,
        projector_path: str | Path | None = None,
        pre_trained: bool = True,
        coreset_sampling_ratio: float = 0.1,
        num_neighbors: int = 9,
        max_reference: int = 16384,
        precision: str | PrecisionType = PrecisionType.FLOAT16,
        pre_processor: PreProcessor | bool = True,
        post_processor: PostProcessor | bool = True,
        evaluator: Evaluator | bool = True,
        visualizer: Visualizer | bool = True,
    ) -> None:
        precision = PrecisionType(precision.lower()) if isinstance(precision, str) else precision
        # PatchCore gets a small untrained backbone, which is then replaced.
        super().__init__(
            backbone="resnet18",
            layers=["layer1"],
            pre_trained=False,
            coreset_sampling_ratio=coreset_sampling_ratio,
            num_neighbors=num_neighbors,
            precision=precision,
            pre_processor=pre_processor,
            post_processor=post_processor,
            evaluator=evaluator,
            visualizer=visualizer,
        )
        # Checkpoints are loaded with weights_only=True, which accepts neither Path nor PrecisionType objects.
        self.hparams["projector_path"] = None if projector_path is None else str(projector_path)
        self.hparams["precision"] = precision.value

        extractor = ADPretrainFeatureExtractor(
            projector_path=(projector_path or PROJECTOR_PATH) if pre_trained else None,
            pre_trained=pre_trained,
            max_reference=max_reference,
        )
        self.model.feature_extractor = extractor.to(self.model.memory_bank.dtype)
        self.model.layers = list(extractor.layers)
        self.model.backbone = BACKBONE
        self._sources: dict[str, int] = {}

    @classmethod
    def configure_pre_processor(
        cls,
        image_size: tuple[int, int] | None = None,
        center_crop_size: tuple[int, int] | None = None,
    ) -> PreProcessor:
        """Configure the default pre-processor.

        Args:
            image_size (tuple[int, int] | None): Size the images are resized to. Best a multiple of 14, the patch size.
                Defaults to ``(518, 518)``.
            center_crop_size (tuple[int, int] | None): Size of an optional centre crop. Defaults to ``None``.

        Returns:
            PreProcessor: Resize, optional crop, slight blur and ImageNet normalisation.
        """
        transforms: list[Transform] = [Resize(image_size or (518, 518), antialias=True)]
        if center_crop_size is not None:
            transforms.append(CenterCrop(center_crop_size))
        transforms += [
            GaussianBlur(3, sigma=1.05),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        return PreProcessor(transform=Compose(transforms))

    def _source(self, paths: list[str]) -> torch.Tensor:
        """Get a number per image path, the same for repeated images."""
        numbers = [self._sources.setdefault(str(path), len(self._sources)) for path in paths]
        return torch.tensor(numbers, dtype=torch.long, device=self.device)

    def on_train_start(self) -> None:
        """Fill the reference bank with one pass over the training images."""
        super().on_train_start()
        self._sources = {}
        extractor = self.model.feature_extractor
        transform = getattr(self.pre_processor, "transform", None) or nn.Identity()
        features: dict[str, list[torch.Tensor]] = {level: [] for level in extractor.layers}
        sources = []
        for batch in self.trainer.datamodule.train_dataloader():
            for level, feature in extractor.encode(transform(batch.image.to(self.device))).items():
                features[level].append(feature)
            sources.append(self._source(batch.image_path))
        extractor.set_reference({level: torch.cat(feature) for level, feature in features.items()}, torch.cat(sources))
        logger.info("ADPretrain stored %d good patches per level.", len(extractor.reference_l2))

    def training_step(self, batch: Batch, *args, **kwargs) -> torch.Tensor:
        """Collect the embeddings of a batch.

        Args:
            batch (Batch): Batch of good images.
            *args: Additional arguments (unused).
            **kwargs: Additional keyword arguments (unused).

        Returns:
            torch.Tensor: Dummy loss for Lightning.
        """
        extractor = self.model.feature_extractor
        extractor.query_sources = self._source(batch.image_path)  # type: ignore[attr-defined]
        try:
            return super().training_step(batch, *args, **kwargs)
        finally:
            extractor.query_sources = None
