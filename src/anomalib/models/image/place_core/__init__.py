# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PlaceCore: PatchCore on projected residual features, with a colour check at the matching place.

Example:
    >>> from anomalib.models.image import PlaceCore
    >>> model = PlaceCore()  # doctest: +SKIP

See Also:
    - :class:`anomalib.models.image.place_core.lightning_model.PlaceCore`
    - :class:`anomalib.models.image.place_core.torch_model.PlaceCoreModel`
"""

from .lightning_model import PlaceCore

__all__ = ["PlaceCore"]
