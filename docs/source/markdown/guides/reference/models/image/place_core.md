# PlaceCore

PatchCore on projected residual features of DINOv2, with a colour check at the matching place. It needs only good
images and finds both unusual patches and parts of the wrong colour at a place, for example swapped cables.

PlaceCore Fine (the optional fine check) and PlaceCore Zoom are not part of this implementation.

## API

```{eval-rst}
.. automodule:: anomalib.models.image.place_core.lightning_model
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: anomalib.models.image.place_core.torch_model
   :members:
   :show-inheritance:
```
