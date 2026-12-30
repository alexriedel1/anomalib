# PlaceCore

PatchCore on projected residual features of DINOv2, with a colour check at the matching place.

Model Type: Segmentation

The [paper](placecore_paper.pdf) and the [poster](placecore_poster.pdf) explain every step.

## Description

1. **Even light.** Every image gets the brightness and the brightness centre of the good images.
2. **Features.** DINOv2 ViT-B/14 with registers, blocks 6, 9 and 12, at 518 x 518 pixels.
3. **Residual.** Each patch minus a blend of its 16 most similar good patches.
4. **Projector.** A pretrained network per block, trained once and the same for every product.
5. **Basic score.** Distance to the nearest entry of the memory bank, as in PatchCore.
6. **Colour check.** The patch is compared in colour with the same place on the 3 most similar good images. A Lab
   difference above 25 raises the score.

Only good images are needed, and nothing is trained by backpropagation. The colour check works best if the parts always
lie in roughly the same place. Parts scattered at random can raise false alarms.

## Usage

The projector weights come with anomalib (`weights/dinov2_reg4_projector_v4_ep3.pth`). Pass `projector_path` to use
others. The DINOv2 weights are downloaded from Hugging Face on first use.

```python
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import PlaceCore

datamodule = Folder(name="parts", root="./datasets/parts", normal_dir="good")
model = PlaceCore()

engine = Engine()
engine.fit(model=model, datamodule=datamodule)
engine.export(model=model, export_type="torch")
```

- Images must stay in colour: do not add `Grayscale` to a custom pre-processor.
- Only the Torch export is supported, not ONNX or OpenVINO.

## License

The projector is based on [ADPretrain](https://github.com/xcyao00/ADPretrain) (MIT, see [LICENSE](LICENSE)).
