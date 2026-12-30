# ADPretrain

PatchCore on projected residual features of DINOv2. Each patch is compared with its most similar good patch, and a
pretrained projector turns the difference into features in which defects stand out. It needs only good images and is good
at small defects.

[PlaceCore](place_core.md) is the successor, with a light correction and a colour check at the matching place.

The projector weights come with anomalib. Only the Torch export is supported.

## API

```{eval-rst}
.. automodule:: anomalib.models.image.adpretrain.lightning_model
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: anomalib.models.image.adpretrain.torch_model
   :members:
   :show-inheritance:
```
