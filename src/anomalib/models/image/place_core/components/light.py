# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Light correction: gives every image the brightness and the brightness centre of the good training images.

The correction is one smooth gain ``exp(a + b x + c y)`` over the whole image, the same for red, green and blue. It
evens out darker, brighter and one-sided light, not local shadows or reflections.
"""

import torch
from torch.nn import functional as F  # noqa: N812

GRID = 37  # the light is measured on GRID x GRID cells
NEWTON_STEPS = 10
MAX_GAIN = 4.0


def _axes(height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the x and y position of every cell, from -1 to 1."""
    y = torch.linspace(-1, 1, height, device=device)
    x = torch.linspace(-1, 1, width, device=device)
    return x.expand(height, width), y[:, None].expand(height, width)


def _measure(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the brightness per cell (B, cells) and the position of the cells (cells, 2)."""
    brightness = F.adaptive_avg_pool2d(images.float().mean(1, keepdim=True), GRID).flatten(1).clamp_min(1e-4)
    positions = torch.stack([axis.flatten() for axis in _axes(GRID, GRID, images.device)], 1)
    return brightness, positions


def light_statistics(images: torch.Tensor) -> torch.Tensor:
    """Measure the light of images.

    Args:
        images (torch.Tensor): RGB images (B, 3, H, W) in the range [0, 1].

    Returns:
        torch.Tensor: (B, 3) with mean brightness, and x and y of the brightness centre.
    """
    brightness, positions = _measure(images)
    centre = brightness @ positions / brightness.sum(1, keepdim=True)
    return torch.cat([brightness.mean(1, keepdim=True), centre], 1)


def balance_light(images: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Correct images so that their light matches the target.

    Args:
        images (torch.Tensor): RGB images (B, 3, H, W) in the range [0, 1].
        target (torch.Tensor): Mean brightness, and x and y of the brightness centre, see :func:`light_statistics`.

    Returns:
        torch.Tensor: Corrected images (B, 3, H, W) in the range [0, 1].
    """
    brightness, positions = _measure(images)
    slope = brightness.new_zeros(len(images), 2)
    damping = 1e-4 * torch.eye(2, device=images.device)
    for _ in range(NEWTON_STEPS):
        weight = brightness * (slope @ positions.T).exp()
        weight = weight / weight.sum(1, keepdim=True)
        centre = weight @ positions
        covariance = torch.einsum("bn,ni,nj->bij", weight, positions, positions)
        covariance = covariance - centre[:, :, None] * centre[:, None] + damping
        step = torch.linalg.solve(covariance, target[1:] - centre).clamp(-0.5, 0.5)
        slope = (slope + step).clamp(-2, 2)
    level = (target[0] / (brightness * (slope @ positions.T).exp()).mean(1)).log()
    x, y = _axes(images.shape[-2], images.shape[-1], images.device)
    gain = (level[:, None, None] + slope[:, 0, None, None] * x + slope[:, 1, None, None] * y).exp()
    return (images * gain.clamp(1 / MAX_GAIN, MAX_GAIN)[:, None]).clamp(0, 1)
