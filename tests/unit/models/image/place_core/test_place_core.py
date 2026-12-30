# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for PlaceCore. The backbone and projector are untrained, so no weights are needed."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from anomalib.models import PlaceCore
from anomalib.models.image.place_core.components import balance_light, colour_difference, lab_patches, light_statistics
from anomalib.models.image.place_core.torch_model import PATCH_SIZE, PlaceCoreModel, blend_weights

SIDE = 10 * PATCH_SIZE


def normalise(rgb: torch.Tensor) -> torch.Tensor:
    """Apply the ImageNet normalisation."""
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    return (rgb - mean.view(3, 1, 1)) / std.view(3, 1, 1)


@pytest.fixture(scope="module")
def good_images() -> torch.Tensor:
    """Four similar RGB images with the same coarse pattern."""
    generator = torch.Generator().manual_seed(0)
    pattern = F.interpolate(torch.rand(1, 3, 10, 10, generator=generator), size=(SIDE, SIDE), mode="bilinear")
    return (0.2 + 0.5 * pattern + 0.02 * torch.rand(4, 3, SIDE, SIDE, generator=generator)).clamp(0, 1)


@pytest.fixture(scope="module")
def fitted(good_images: torch.Tensor) -> PlaceCoreModel:
    """Model that was set up with the good images, without the Lightning part."""
    torch.manual_seed(0)
    model = PlaceCoreModel(pre_trained=False)
    images, sources = normalise(good_images), torch.arange(4)
    model.set_light(model.measure_light(images))
    prepared, rgb = model.prepare(images)
    features = model.encode(prepared)
    model.set_reference(features, sources)
    model.set_places(model.describe(features), lab_patches(rgb, PATCH_SIZE))
    model.collect(images, sources)
    model.subsample_embedding(0.5)
    return model


def test_blend_weights_find_the_patch() -> None:
    """A patch between two good patches is explained by their mean, and the weights sum to 1."""
    good = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 9.0]])
    weights = blend_weights((good - torch.tensor([0.5, 0.5, 0.0]))[None], ridge=1e-6)[0]
    assert torch.allclose(weights, torch.tensor([0.5, 0.5, 0.0]), atol=1e-3)


def test_lab_matches_reference_values() -> None:
    """Check white and pure red against the known CIE Lab values."""
    colours = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    lab = lab_patches(colours[:, :, None, None].expand(-1, -1, PATCH_SIZE, PATCH_SIZE), PATCH_SIZE)[:, 0]
    assert torch.allclose(lab, torch.tensor([[100.0, 0.0, 0.0], [53.24, 80.09, 67.20]]), atol=0.1)


def test_light_correction_undoes_uneven_light(good_images: torch.Tensor) -> None:
    """Darker images with a light slope are brought back to the light of the good images."""
    target = light_statistics(good_images).mean(0)
    slope = torch.linspace(-0.4, 0.4, SIDE).exp()
    dark = good_images * 0.6 * slope
    corrected = balance_light(dark, target)
    assert torch.allclose(light_statistics(corrected), target.expand(4, 3), atol=0.02)
    assert (corrected - good_images).abs().mean() < 0.1 * (dark - good_images).abs().mean()


def test_colour_check_tolerates_shift_but_not_swap() -> None:
    """Moved parts are accepted, swapped colours are not."""
    height, width = 12, 9  # not square, to catch mixed-up axes
    generator = torch.Generator().manual_seed(1)
    features = F.normalize(torch.rand(height, width, 32, generator=generator) - 0.5, dim=2)
    colours = 100 * torch.rand(height, width, 3, generator=generator)
    good = features.flatten(0, 1)[None], colours.flatten(0, 1)[None]

    moved = [t.roll((2, 1), (0, 1)).flatten(0, 1) for t in (features, colours)]
    moved_difference = colour_difference(*moved, *good, (height, width)).reshape(height, width)
    assert moved_difference[3:, 2:].max() < 1e-3

    swapped = colours.clone()
    swapped[5, 4] = colours[5, 4] + 60
    difference = colour_difference(features.flatten(0, 1), swapped.flatten(0, 1), *good, (height, width))
    assert difference.argmax() == 5 * width + 4


@pytest.mark.parametrize("size", [(SIDE, SIDE), (SIDE, SIDE + 5)])
def test_output_shapes(fitted: PlaceCoreModel, good_images: torch.Tensor, size: tuple[int, int]) -> None:
    """Maps have the size of the input, also if it is not a multiple of the patch size."""
    images = F.pad(normalise(good_images[:2]), (0, size[1] - SIDE, 0, size[0] - SIDE), mode="replicate")
    output = fitted(images)
    assert output.pred_score.shape == (2,)
    assert output.anomaly_map.shape == (2, 1, *size)
    assert output.pred_score.isfinite().all()


def test_wrong_colour_raises_score(fitted: PlaceCoreModel, good_images: torch.Tensor) -> None:
    """A part in a very different colour triggers the colour check at its place only."""
    wrong = good_images[:1].clone()
    wrong[..., 3 * PATCH_SIZE : 6 * PATCH_SIZE, 3 * PATCH_SIZE : 6 * PATCH_SIZE] = torch.tensor([0.0, 0.0, 1.0]).view(
        3,
        1,
        1,
    )
    _, good_factor = fitted.score_patches(normalise(good_images[:1]))
    _, factor = fitted.score_patches(normalise(wrong))
    assert good_factor.max() == 1
    assert factor[0, 4, 4] > 1.5
    assert factor[0, 8:, 8:].max() == 1


def test_state_dict_round_trip(fitted: PlaceCoreModel, good_images: torch.Tensor) -> None:
    """A fresh model gives the same scores after loading the state dict."""
    fresh = PlaceCoreModel(pre_trained=False)
    fresh.load_state_dict(fitted.state_dict())
    images = normalise(good_images[:2])
    assert torch.equal(fresh(images).pred_score, fitted(images).pred_score)


def test_hyperparameters_load_with_weights_only(tmp_path: Path) -> None:
    """Checkpoints with Path or enum objects among the hyperparameters could not be loaded again."""
    model = PlaceCore(projector_path=Path("weights.pth"), pre_trained=False)
    torch.save(dict(model.hparams), tmp_path / "hparams.pt")
    stored = torch.load(tmp_path / "hparams.pt", weights_only=True)
    assert stored["projector_path"] == "weights.pth"
    assert PlaceCore(**stored).model.vit.patch_embed.proj.weight.dtype == torch.bfloat16


def test_errors() -> None:
    """Missing weights and an empty memory bank give clear errors."""
    model = PlaceCoreModel(pre_trained=False)
    with pytest.raises(ValueError, match="Memory bank is empty"):
        model(torch.rand(1, 3, SIDE, SIDE))
    with pytest.raises(FileNotFoundError, match="projector weights not found"):
        model.load_projector(Path("missing.pth"))
