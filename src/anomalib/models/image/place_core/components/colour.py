# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Colour check at the matching place.

Patch features hardly notice colour, and a patch search accepts a good patch from anywhere in the image. A swapped part
(for example two cables in the wrong order) therefore looks normal. Here every patch is compared in colour with the
*same place* of the most similar good images. The place is found by shifting the good image until the surroundings of
the patch fit best, so parts may move a little.
"""

import torch
from torch.nn import functional as F  # noqa: N812

NUM_IMAGES = 3  # good images each test image is compared with
MAX_SHIFT = 8  # largest shift, in patches
AREA = 4  # half width of the compared surroundings, in patches


def lab_patches(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Get the mean Lab colour of every patch.

    Args:
        images (torch.Tensor): RGB images (B, 3, H, W) in the range [0, 1].
        patch_size (int): Side of a patch in pixels.

    Returns:
        torch.Tensor: Colours (B, patches, 3), white point D65, with L from 0 to 100.
    """
    linear = torch.where(images > 0.04045, ((images + 0.055) / 1.055) ** 2.4, images / 12.92)
    to_xyz = images.new_tensor([
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ])
    white = images.new_tensor([0.950456, 1.0, 1.088754]).view(3, 1, 1)
    xyz = torch.einsum("ij,bjhw->bihw", to_xyz, linear) / white
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    lab = torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)
    return F.avg_pool2d(lab, patch_size).flatten(2).transpose(1, 2)


def colour_difference(
    features: torch.Tensor,
    colours: torch.Tensor,
    good_features: torch.Tensor,
    good_colours: torch.Tensor,
    grid: tuple[int, int],
) -> torch.Tensor:
    """Compare the colour of every patch of one image with the matching place on good images.

    Args:
        features (torch.Tensor): Unit-length features of the image (N, D).
        colours (torch.Tensor): Lab colours of the image (N, 3).
        good_features (torch.Tensor): Unit-length features of the good images (M, N, D).
        good_colours (torch.Tensor): Lab colours of the good images (M, N, 3).
        grid (tuple[int, int]): Number of patches vertically and horizontally, ``N = grid[0] * grid[1]``.

    Returns:
        torch.Tensor: Lab distance per patch (N,), the smallest over the compared images.
    """
    height, width = grid
    count, device = len(features), features.device
    flat = good_features.flatten(0, 1)
    distance = flat.pow(2).sum(1) - 2 * features @ flat.T + features.pow(2).sum(1, keepdim=True)
    distance = distance.clamp_min(0).sqrt().reshape(count, -1, count)  # (patch, good image, patch of the good image)
    similar = distance.amin(2).mean(0).topk(min(NUM_IMAGES, len(good_features)), largest=False).indices

    y = torch.arange(count, device=device) // width
    x = torch.arange(count, device=device) % width
    shift = torch.arange(-MAX_SHIFT, MAX_SHIFT + 1, device=device)
    shift_y, shift_x = shift.repeat_interleave(len(shift)), shift.repeat(len(shift))
    to_y, to_x = y + shift_y[:, None], x + shift_x[:, None]
    inside = (to_y >= 0) & (to_y < height) & (to_x >= 0) & (to_x < width)
    target = (to_y.clamp(0, height - 1) * width + to_x.clamp(0, width - 1)).T  # (patch, shift)
    inside = inside.float().reshape(-1, 1, height, width)

    # The surroundings without the 3 x 3 patches in the middle: a wrong part must not choose its own place.
    ring = torch.ones(1, 1, 2 * AREA + 1, 2 * AREA + 1, device=device)
    ring[..., AREA - 1 : AREA + 2, AREA - 1 : AREA + 2] = 0
    cover = F.conv2d(inside, ring, padding=AREA)
    full_cover = F.conv2d(torch.ones(1, 1, height, width, device=device), ring, padding=AREA)
    not_allowed = (cover < 0.5 * full_cover) | (inside == 0)

    result = []
    for index in similar.tolist():
        cost = distance[:, index].gather(1, target).T.reshape(-1, 1, height, width)
        cost = F.conv2d(cost * inside, ring, padding=AREA) / cover.clamp_min(1)
        best = cost.masked_fill(not_allowed, float("inf")).reshape(len(shift_y), count).argmin(0)
        place_y, place_x = y + shift_y[best], x + shift_x[best]
        # one patch of tolerance around the place
        near = torch.stack(
            [
                (place_y + dy).clamp(0, height - 1) * width + (place_x + dx).clamp(0, width - 1)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ],
            1,
        )
        result.append((good_colours[index][near] - colours[:, None]).norm(dim=2).amin(1))
    return torch.stack(result).amin(0)
