# ADPretrain

PatchCore on projected residual features of DINOv2. Good at small defects.

Model Type: Segmentation

## Description

1. **Features.** DINOv2 ViT-B/14 with registers, blocks 6, 9 and 12, at 518 x 518 pixels.
2. **Residual.** Each patch minus its most similar good patch.
3. **Projector.** A pretrained network per block. It was trained once on other products and is the same for every
   product.
4. **PatchCore.** The projected residuals are compared with a memory bank of good images.

Only good images are needed, and nothing is trained by backpropagation.

### ADPretrain or PlaceCore?

[PlaceCore](../place_core/README.md) is the successor. It adds a light correction, a smoother residual, a newer
projector and a colour check at the matching place, which finds swapped parts. Use ADPretrain if images must be grey or
parts lie at random places.

## Usage

```python
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import ADPretrain

datamodule = Folder(name="parts", root="./datasets/parts", normal_dir="good")
model = ADPretrain()

engine = Engine()
engine.fit(model=model, datamodule=datamodule)
engine.export(model=model, export_type="torch")
```

- The projector weights come with anomalib (`weights/dinov2_reg4_adpretrain_v2small_ep2.pth`). Pass `projector_path` to
  use others. The DINOv2 weights are downloaded from Hugging Face on first use.
- Only the Torch export is supported, not ONNX or OpenVINO.
- `get_model("adpretrain")` works as well.

## Projector weights

| File                                               | Training                                                                                           |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `dinov2_reg4_adpretrain_v2small_ep2.pth` (default) | Real-IAD and Real-IAD Variety, then fine-tuned for small defects, epoch 2                          |
| `dinov2_reg4_projector_v4_ep3.pth` (in PlaceCore)  | As above, trained together with a branch for missing parts, epoch 3. Also works with `ADPretrain`. |

## License

The method and the projector are based on [ADPretrain](https://github.com/xcyao00/ADPretrain) (MIT, see
[LICENSE](LICENSE)).
