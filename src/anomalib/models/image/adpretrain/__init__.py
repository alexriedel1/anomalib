# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ADPretrain: PatchCore on projected residual features of DINOv2.

Example:
    >>> from anomalib.models import ADPretrain
    >>> model = ADPretrain()  # doctest: +SKIP

See Also:
    - :class:`anomalib.models.image.adpretrain.lightning_model.ADPretrain`
    - :class:`anomalib.models.image.adpretrain.torch_model.ADPretrainFeatureExtractor`
"""

from .lightning_model import ADPretrain

__all__ = ["ADPretrain"]
