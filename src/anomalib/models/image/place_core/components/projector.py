# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Original Code
# Copyright (c) 2025 Xincheng Yao
# https://github.com/xcyao00/ADPretrain
# SPDX-License-Identifier: MIT

"""Projector for residual features: cross attention to learned reference tokens, followed by an MLP.

Shortened copy of the ADPretrain projector. The module names match the original, so its weights load unchanged.
"""

import torch
from torch import nn


class SqueezeExcite(nn.Module):
    """Squeeze-and-excitation over the patches of one image.

    Args:
        channels (int): Number of channels.
        reduced (int): Number of channels in between.
    """

    def __init__(self, channels: int, reduced: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale the channels of ``x`` (B, N, C) by gates computed from their mean over the patches."""
        gate = self.fc2(torch.relu(self.fc1(x.mean(dim=1, keepdim=True))))
        return x * torch.sigmoid(gate)


class ProjectorMLP(nn.Module):
    """Two linear layers with squeeze-and-excitation in between.

    Args:
        dim (int): Feature size.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)
        self.se = SqueezeExcite(4 * dim, 4 * dim // 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` (B, N, C)."""
        return self.fc2(self.act(self.se(self.fc1(x))))


class ProjectorLayer(nn.Module):
    """Removes what the learned reference tokens can explain, then applies the MLP.

    Args:
        dim (int): Feature size.
        num_heads (int): Number of attention heads.
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = ProjectorMLP(dim)

    def forward(self, x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Project ``x`` (B, N, C) given the ``reference`` tokens (B, M, C)."""
        explained, _ = self.cross_attn(x, reference, reference, need_weights=False)
        x = x - explained
        return self.mlp(x) + x


class ReferenceProjection(nn.Module):
    """Linear layer for the reference tokens, stored as a 1 x 1 convolution as in the original.

    Args:
        dim (int): Feature size.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.project = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` (B, M, C)."""
        return self.project(x.transpose(1, 2)).transpose(1, 2)


class ResidualProjector(nn.Module):
    """Projector of one feature level: (B, C, H, W) residuals -> (B, C, H, W) projected features.

    Args:
        dim (int): Feature size. Defaults to ``768``.
        num_heads (int): Number of attention heads. Defaults to ``16``.
        num_tokens (int): Number of learned reference tokens. Defaults to ``2048``.
    """

    def __init__(self, dim: int = 768, num_heads: int = 16, num_tokens: int = 2048) -> None:
        super().__init__()
        self.layers = nn.ModuleList([ProjectorLayer(dim, num_heads)])
        self.x_ref = nn.Parameter(torch.randn(1, num_tokens, dim))
        self.ref_proj = ReferenceProjection(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project the residual features ``x`` (B, C, H, W)."""
        reference = self.ref_proj(self.x_ref.expand(len(x), -1, -1))
        height, width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            x = layer(x, reference)
        return x.transpose(1, 2).unflatten(2, (height, width))
