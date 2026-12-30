# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for ADPretrain. The DINOv2 backbone is untrained, so nothing is downloaded."""

from pathlib import Path

import pytest
import torch

from anomalib.models import ADPretrain, get_model
from anomalib.models.image.adpretrain.lightning_model import PROJECTOR_PATH
from anomalib.models.image.adpretrain.torch_model import BLOCKS, PATCH_SIZE, ADPretrainFeatureExtractor
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from anomalib.models.image.place_core.lightning_model import PROJECTOR_PATH as PLACE_CORE_PROJECTOR_PATH

SIDE = 6 * PATCH_SIZE


@pytest.fixture(scope="module")
def images() -> torch.Tensor:
    """Three random images."""
    return torch.randn(3, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def fitted(images: torch.Tensor) -> PatchcoreModel:
    """Model that was set up with the images, without the Lightning part."""
    torch.manual_seed(0)
    model = ADPretrain(pre_trained=False, precision="float32").model
    extractor, sources = model.feature_extractor, torch.arange(3)
    extractor.set_reference(extractor.encode(images), sources)
    model.train()
    extractor.query_sources = sources
    model(images)
    extractor.query_sources = None
    model.subsample_embedding(0.5)
    return model.eval()


@pytest.mark.parametrize("size", [(SIDE, SIDE), (SIDE, SIDE + 5)])
def test_output_shapes(fitted: PatchcoreModel, size: tuple[int, int]) -> None:
    """Maps have the size of the input, also if it is not a multiple of the patch size."""
    output = fitted(torch.randn(2, 3, *size))
    assert output.pred_score.shape == (2,)
    assert output.anomaly_map.shape == (2, 1, *size)
    assert output.pred_score.isfinite().all()


def test_residual_leaves_out_own_image(fitted: PatchcoreModel, images: torch.Tensor) -> None:
    """A stored image has no residual at inference, but has one during training."""
    extractor = fitted.feature_extractor
    features = extractor.encode(images)["l4"]
    assert extractor.residual(features, "l4").abs().max() == 0
    extractor.query_sources = torch.arange(3)
    try:
        assert extractor.residual(features, "l4").abs().flatten(1).amax(1).min() > 0
    finally:
        extractor.query_sources = None


def test_residual_does_not_depend_on_chunks(fitted: PatchcoreModel) -> None:
    """The search in parts finds the same patches as one search."""
    extractor = fitted.feature_extractor
    features = extractor.encode(torch.randn(1, 3, SIDE, SIDE))["l2"]
    whole = extractor.residual(features, "l2")
    extractor.chunk_size = 7
    try:
        assert torch.equal(extractor.residual(features, "l2"), whole)
    finally:
        extractor.chunk_size = 4096


def test_reference_is_limited() -> None:
    """At most ``max_reference`` patches are stored, with the number of their image."""
    extractor = ADPretrainFeatureExtractor(pre_trained=False, max_reference=10)
    extractor.set_reference({"l2": torch.rand(2, 768, 4, 4)}, torch.tensor([5, 7]))
    assert extractor.reference_l2.shape == (10, 768)
    assert set(extractor.reference_source_l2.tolist()) <= {5, 7}


def test_state_dict_round_trip(fitted: PatchcoreModel, images: torch.Tensor) -> None:
    """A fresh model gives the same scores after loading the state dict."""
    fresh = ADPretrain(pre_trained=False, precision="float32").model.eval()
    fresh.load_state_dict(fitted.state_dict())
    assert torch.equal(fresh(images + 0.1).pred_score, fitted(images + 0.1).pred_score)


@pytest.mark.parametrize("path", [PROJECTOR_PATH, PLACE_CORE_PROJECTOR_PATH])
def test_bundled_weights_load(path: Path) -> None:
    """The weights of both models are in the package, complete, and fit the projector."""
    extractor = ADPretrainFeatureExtractor(projector_path=path, pre_trained=False)
    assert set(extractor.projector) == set(BLOCKS)


def test_hyperparameters_load_with_weights_only(tmp_path: Path) -> None:
    """Path or enum objects among the hyperparameters would make checkpoints unreadable."""
    model = ADPretrain(projector_path=Path("weights.pth"), pre_trained=False)
    torch.save(dict(model.hparams), tmp_path / "hparams.pt")
    stored = torch.load(tmp_path / "hparams.pt", weights_only=True)
    assert stored["projector_path"] == "weights.pth"
    assert stored["precision"] == "float16"


def test_model_is_registered() -> None:
    """The model can be created by name and runs in bfloat16 by default."""
    model = get_model("adpretrain", pre_trained=False)
    assert isinstance(model, ADPretrain)
    assert next(model.model.feature_extractor.parameters()).dtype == torch.bfloat16


def test_errors() -> None:
    """Missing weights and an empty reference bank give clear errors."""
    extractor = ADPretrainFeatureExtractor(pre_trained=False)
    with pytest.raises(ValueError, match="reference bank"):
        extractor(torch.rand(1, 3, SIDE, SIDE))
    with pytest.raises(FileNotFoundError, match="projector weights not found"):
        extractor.load_projector("missing.pth")
