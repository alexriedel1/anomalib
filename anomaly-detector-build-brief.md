# Build brief: fast-setup anomaly detector for an inspection box

You are building this from scratch. You have not seen the discussion behind it, so everything you need is here. Work stage by stage, and stop at each checkpoint to show results before you continue.

## 1. Goal

Build a visual anomaly detector for industrial quality inspection that:

- finds **small surface defects** (scratches, dents, stains, contamination)
- finds **logical defects** (missing, extra, swapped or misplaced parts)
- learns a new product from **good images only**
- needs **about ten minutes of setup per product**
- runs on an **NVIDIA Jetson Orin NX**

Long training per product is not acceptable. A model may be trained once, offline, and shipped frozen.

## 2. Ask the user before you start

| Question                                                                    | Default if unknown                         |
| --------------------------------------------------------------------------- | ------------------------------------------ |
| Orin NX with 8 GB or 16 GB?                                                 | Design for 8 GB                            |
| Must setup run on the box itself?                                           | Yes                                        |
| Maximum time per image?                                                     | 200 ms, a placeholder to confirm           |
| How many good images per product?                                           | Support 10 to 200                          |
| Camera resolution, and smallest defect in pixels?                           | Read the resolution from the images        |
| Are parts always in the same position and rotation?                         | No; measure it                             |
| Which defects matter most, and are any defect photos available for testing? | Start with public datasets                 |
| What development machine and GPU?                                           | Detect it                                  |
| Will the product be sold with closed source code?                           | Yes, so avoid AGPL and non-commercial code |

## 3. Design at a glance

One frozen backbone feeds several cheap checks. Each check is fitted with closed-form statistics.

```text
image -> resize -> frozen backbone -> patch features -+-> surface check (PCA)     -> s_surface
  |                                                    +-> layout check (neighbours) -> s_layout
  |                                                    +-> word count check          -> s_words
  +-> full-resolution scan -> a few crops -> backbone -> crop PCA                    -> s_zoom

add-on 1: part check with segmentation masks -> s_parts
add-on 2: tiny classifier trained on fake defects -> s_fake

all scores -> scaled on held-out good images -> combined -> OK / NG + heat map + reason
```

Build the core first, then test each add-on separately. The combination has **not been tested by anyone yet**. Treat every idea as a hypothesis, and drop it if it does not earn its time.

## 4. Rules for the whole project

1. **Split the good images** into `fit` (about 70%) and `calib` (about 30%). Never fit on `calib`.
2. **Never tune on test defects.** Choose settings on some products and report on others.
3. **Set thresholds from good images only.** Report missed defects and false alarms at that threshold, not only AUROC.
4. **Do not normalise each image's score map to 0-1 before scoring.** That hides whether an image is abnormal. Do it for display only.
5. **Log time and peak memory** for setup and for inspection in every experiment.
6. **Keep each check behind the same interface**, so it can be switched on and off:

```python
class Check:
    name: str
    def fit(self, feats, images): ...      # good images only
    def score(self, feats, image): ...     # returns (image_score, heat_map or None, reason)
    def save(self, path): ...
    def load(self, path): ...
```

## 5. Stage 0: data, metrics and backbone timing

**Data**

- MVTec LOCO for logical defects
- MVTec AD 2 for small defects
- MVTec AD and VisA as sanity checks
- The user's own images as soon as possible

The MVTec LOCO page states CC BY-NC-SA 4.0, which excludes commercial use. Check the terms of every dataset before using it for a commercial product.

**Metrics**

- Image AUROC, reported separately for logical and structural defects
- Missed defects and false alarms at the good-only threshold
- AU-PRO with a 5% false-positive limit for localisation
- Recall grouped by defect area in **original** pixels
- The same results on dimmed (0.8, 0.6, 0.4 brightness) and zoomed-out (5, 10, 15%) test images

**Backbones to time**, at 448 and 672 px (use the nearest multiple of the patch size), FP16, batch 1:

| Backbone                        | Why                                                      | Licence note                                |
| ------------------------------- | -------------------------------------------------------- | ------------------------------------------- |
| DINOv2 ViT-S/14, with registers | Safe default; SubspaceAD uses the DINOv2 family          | Code is Apache 2.0; confirm for the weights |
| ADiT Small or Base              | Only 3.1M or 5.5M parameters, made for anomaly detection | Repository is Apache 2.0                    |
| DINOv3 ViT-S/16                 | Newer features                                           | Meta's own licence; read its terms          |

Develop in PyTorch, then export to ONNX and TensorRT. Compare exported features with PyTorch features (cosine similarity above 0.99) before trusting any speed figure.

**Checkpoint 0:** a table of time and memory per backbone. If the Jetson is not available, say clearly that the numbers come from another machine.

**Setup budget:** ten minutes is 600 s. At 50 ms per backbone pass, that is at most 12,000 passes before any fitting. Images x copies x crops must stay well below this limit.

## 6. Stage 1: surface check (SubspaceAD idea)

**Idea:** patches from good products vary only in certain ways. PCA finds those directions. A defect contains something they cannot explain, and the size of that leftover is the score.

1. Extract patch features and average several middle-to-late layers.
2. Compute the mean `mu` and covariance of all good patches, one image at a time. Do not keep all patches in memory.
3. Keep the top directions `C` that explain 99% of the variance.
4. Patch score: `|| (x - mu) - C C^T (x - mu) ||^2`
5. Image score: mean of the highest 1% of patch scores.
6. Heat map: upsample the patch scores and smooth lightly.

**Settings in the paper:** DINOv2 ViT-G/14 at 672 px, layers 22 to 28 averaged, 99% variance, 30 random rotations per image. ViT-G is too large for this box. ViT-S has only 12 layers, so test which layers to average; layers 6 to 10 are a reasonable first try. Keep the variance between 95% and 99%, because the paper's accuracy collapses at 100%.

**Rotated copies:** use them only if the product can really appear rotated. They hurt products where orientation matters.

**More good images help.** The paper reports this image AUROC:

| Good images       | MVTec AD | VisA  |
| ----------------- | -------- | ----- |
| 1                 | 97.1%    | 93.2% |
| 4                 | 98.0%    | 94.7% |
| Full training set | 99.2%    | 98.2% |

The stored model does not grow with the number of images. Varied images should help more than near-duplicates.

**Experiments**

- 4, 16, 64 and all good images: where does the gain level off?
- One subspace against several small ones, by k-means cluster or by image region. This is an untested idea: one broad subspace may let defects through when a product has several normal looks.
- With and without dimmed and slightly zoomed copies in the fit set.

**Checkpoint 1:** results against a simple PatchCore baseline that uses the same backbone. Include setup time, time per image and model size.

## 7. Stage 2: small defects with scan and zoom

**Idea:** shrinking a large image can erase a small defect before the backbone sees it. Scan the full-resolution image cheaply, then look closely at a few spots.

1. **Scan:** at full resolution, compute edge and local-contrast energy (for example, difference of Gaussians) in small tiles. Compare each tile with the same area in good images, using median and MAD.
2. **Choose regions:** take the top K tiles from the scan and the top K from the Stage 1 heat map. Start with K = 2 each and merge overlaps.
3. **Zoom:** cut crops from the **original** image and run the backbone on them.
4. **Score:** use a second PCA model fitted on crops of good images at the **same zoom level**. Never score crops with the full-image model.

**Compare five setups:** no zoom, all tiles, crops from the heat map, crops from the scan, and crops from both. Then repeat the crops from an image that was shrunk first. This last test matters: a related method, LoupeAD, kept about 94% of its zoom gain on VisA even with shrunken images, so extra pixels may matter less than expected.

**Checkpoint 2:** keep the scan only if it finds at least 90% of what "all tiles" finds among the smallest quarter of defects, in at most 25% of the time.

## 8. Stage 3: logical defects without part masks

Stage 1 judges each patch alone, so a normal-looking part in the wrong place can pass. Add two cheap checks on the same features.

**Layout check (inspired by PC-Reg):** predict each patch from the patches around it. A missing or misplaced part breaks the prediction.

- Reduce features to about 32 to 64 dimensions first.
- Fit one ridge regression per grid position, using neighbours within 3 to 5 patches and excluding the patch itself.
- There are more inputs than images, so solve the ridge in its dual form (code in section 13).
- Scale the residual at each position using leave-one-out residuals. Plain training residuals are far too small and cause false alarms.
- This needs products in a consistent position. If they move, align the image or its feature grid first.

PC-Reg reports about 5 s of setup on a consumer GPU and 85% AUROC on logical defects, with many false alarms at high recall. Expect it to help, not to solve the problem alone.

**Word count check (inspired by CompActAD):** cluster good patches into about 32 types, then count the types in each image. Compare the counts with those of good images. This costs about a millisecond and catches extra or missing material, but it ignores position. Also try separate counts per image region.

**Checkpoint 3:** logical and structural AUROC on LOCO, per product and per check, on clean, dimmed and zoomed images.

## 9. Stage 4: combine scores and set the threshold

1. Scale each score on `calib`: `z = (score - median) / (1.4826 * MAD + eps)`.
2. Clip negative values to 0.
3. Compare three fixed rules: maximum, plain sum, and p-norm with p = 6.
4. Give less weight to, or switch off, any check that is unstable across `calib` images or their dimmed and zoomed copies.
5. Set the final threshold on the combined `calib` scores.
6. Show which check triggered, so the operator gets a reason.

**Be careful with small calibration sets.** With `n` good calibration images, the lowest false alarm rate you can check directly is about `1 / (n + 1)`. Thirty images cannot support a claim of 0.1%.

**A known risk:** one published method that combined five scores fell from 99.1% to 78.4% on MVTec AD, which has mainly surface defects. Always check that the combination stays close to the surface check alone on such products.

**Checkpoint 4:** this is the complete core design. Compare it with Stage 1 alone. Continue only when setup takes less than ten minutes.

## 10. Add-on 1: part check

**Idea:** cut the image into parts, recognise each part by its features, then check the inventory.

1. **Setup:** segment good images. Describe each mask by its average backbone feature, area, shape and position relative to the whole product.
2. Cluster the masks from all good images into part types. Keep the types that appear reliably.
3. For each type, learn the normal count, size and position ranges.
4. **Inspection:** segment, match masks to types, then check for missing, extra, misplaced or wrongly sized parts.
5. If the masks look unreliable, report "part check uncertain" instead of a defect.

**First test the masks, not the detector.** On good images, does each part get the same count and similar mask every time? If not, fix that or drop this add-on.

**Segmentation options**

| Option                                 | For                                              | Against                                                                         |
| -------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------- |
| FastSAM-s                              | One pass finds all parts; likely fast on Orin NX | Weak on very small objects; **licence problem, see section 12**                 |
| NanoSAM                                | Apache 2.0; 27 ms on the weaker Orin Nano        | Needs a box or point for each part, for example from Stage 3 or fixed positions |
| Grouping backbone patches by part type | No extra model                                   | Coarse; touching parts of the same type merge                                   |

Use segmentation to find parts, not to find small flaws.

**Checkpoint 5:** gain in logical AUROC and in missed defects over the core design, and the extra time per image.

## 11. Add-on 2: tiny classifier trained on fake defects

**Idea:** create defects from good images, then train a very small head on frozen features for a few minutes.

- **Logical fakes:** remove a part by filling it with nearby background, copy a part, swap two parts, move a part.
- **Surface fakes:** thin scratches, small spots, texture patches, local blur. Include very small and low-contrast ones.
- **Head:** two or three small convolution layers that output a heat map. Use focal loss. Do not train the backbone.
- **Time limit:** about three minutes, including making the fakes and extracting their features.

**Main risk:** the head learns the editing marks instead of real defects. To check this:

- Hold out one type of fake completely and test on it.
- Apply the same edit and blending steps to harmless regions, labelled as good.
- Judge the result on real defects only.

**Checkpoint 6:** keep it only if it improves results on real defects across several products.

## 12. Licences

This is a summary, not legal advice. Check every item again before shipping.

| Component       | What was found                                                                                     |
| --------------- | -------------------------------------------------------------------------------------------------- |
| SubspaceAD code | Apache 2.0 licence file                                                                            |
| ADiT code       | Apache 2.0                                                                                         |
| NanoSAM         | Apache 2.0                                                                                         |
| FastSAM         | The README says Apache 2.0, but the licence file is **AGPL-3.0**, and it includes Ultralytics code |
| Ultralytics     | Asks for a paid Enterprise licence for closed commercial and embedded products                     |
| RAD, SuperADD   | Non-commercial; do not reuse their code                                                            |
| MVTec LOCO data | CC BY-NC-SA 4.0                                                                                    |

Keep FastSAM behind an interface so it can be replaced. Do not add it to the main package until the user confirms the licence.

## 13. Reference code

This NumPy code was run on made-up data to check the maths. It is a starting point, not production code. Move the heavy parts to PyTorch on the GPU.

```python
import numpy as np


class SubspaceModel:
    """PCA model of normal patches. Memory use does not grow with the number of images."""

    def __init__(self, dim, var_keep=0.99):
        self.var_keep = var_keep
        self.n = 0
        self.mean = np.zeros(dim)
        self.scatter = np.zeros((dim, dim))

    def update(self, x):
        """x: (patches, dim) from one good image."""
        x = np.asarray(x, dtype=np.float64)
        m = len(x)
        batch_mean = x.mean(0)
        centred = x - batch_mean
        delta = batch_mean - self.mean
        total = self.n + m
        self.scatter += centred.T @ centred + np.outer(delta, delta) * self.n * m / total
        self.mean += delta * m / total
        self.n = total

    def finish(self):
        vals, vecs = np.linalg.eigh(self.scatter / (self.n - 1))
        vals, vecs = np.clip(vals[::-1], 0, None), vecs[:, ::-1]
        ratio = np.cumsum(vals) / vals.sum()
        rank = int(np.searchsorted(ratio, self.var_keep)) + 1
        self.basis = vecs[:, :min(rank, len(vals))]
        return self

    def patch_scores(self, x):
        d = np.asarray(x, dtype=np.float64) - self.mean
        residual = d - (d @ self.basis) @ self.basis.T
        return (residual ** 2).sum(1)


def image_score(patch_scores, top=0.01):
    """Mean of the highest-scoring share of patches."""
    s = np.sort(np.ravel(patch_scores))[::-1]
    return float(s[:max(1, int(np.ceil(top * s.size)))].mean())


class NeighbourRidge:
    """Predicts one grid position from its neighbours. Use one model per position."""

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, neighbours, target):
        """neighbours: (images, inputs), target: (images, dim)."""
        self.x = np.asarray(neighbours, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        kernel = self.x @ self.x.T + 1.0  # + 1 acts as a bias term
        inv = np.linalg.inv(kernel + self.lam * np.eye(len(self.x)))
        self.alpha = inv @ y
        loo = self.alpha / np.diag(inv)[:, None]  # exact leave-one-out residuals
        self.scale = loo.std(0) + 1e-6
        return self

    def score(self, neighbours, target):
        pred = (np.atleast_2d(neighbours) @ self.x.T + 1.0) @ self.alpha
        z = (np.atleast_2d(target) - pred) / self.scale
        return (z ** 2).mean(1)


class RobustScale:
    """Puts scores from different checks on one scale, using held-out good images."""

    def fit(self, scores):
        s = np.asarray(scores, dtype=np.float64)
        self.med = np.median(s)
        self.mad = 1.4826 * np.median(np.abs(s - self.med)) + 1e-9
        return self

    def __call__(self, scores):
        return np.clip((np.asarray(scores) - self.med) / self.mad, 0, None)


def combine(z, p=6):
    """z: (images, checks) of scaled scores."""
    return (np.asarray(z) ** p).sum(1) ** (1 / p)


def threshold(calib_scores, false_alarm=0.05):
    """Flag an image when its score is above this value. Good images only."""
    s = np.sort(np.asarray(calib_scores, dtype=np.float64))
    k = int(np.ceil((len(s) + 1) * (1 - false_alarm)))
    if k > len(s):
        raise ValueError("Too few calibration images for this false alarm rate")
    return float(s[k - 1])
```

## 14. Suggested project layout

```text
detector/
  backbones/      # DINOv2, ADiT; PyTorch, ONNX and TensorRT versions
  checks/         # surface.py, zoom.py, layout.py, words.py, parts.py, fake_head.py
  fusion.py       # scaling, combination, threshold
  setup_product.py    # folder of good images -> one product file
  inspect_image.py    # image + product file -> OK/NG, heat map, reason
  eval/           # datasets, metrics, brightness and zoom tests
  bench/          # time and memory on the target device
  tests/
  configs/
```

## 15. How to work

1. Ask the questions in section 2, then propose a short plan for Stages 0 and 1 only.
2. Start with two LOCO products and two MVTec AD 2 products, so each experiment is quick.
3. At each checkpoint, show a results table, the setup time, and example images of misses and false alarms.
4. Change one thing at a time, and keep a log of what did not work.
5. Move to the Jetson early. Desktop speed says little about the final box.

**The project is done when** a new product can be set up from a folder of good images in under ten minutes on the box, inspection meets the agreed time per image, and the core design beats the PatchCore baseline on both small and logical defects at a threshold set from good images only.

## 16. Sources

The papers were read through automatic summaries, so check exact figures before relying on them.

- SubspaceAD: [paper](https://arxiv.org/abs/2602.23013), [code](https://github.com/CLendering/SubspaceAD)
- ADiT: [paper](https://arxiv.org/abs/2612.12232), [code](https://github.com/cnulab/ADiT)
- PC-Reg, neighbour prediction: [paper](https://www.mdpi.com/2079-9292/15/21/5109)
- CompActAD, word counts: [paper](https://arxiv.org/abs/2612.14091)
- LoupeAD, zoom without training: [paper](https://arxiv.org/abs/2612.35470)
- HiFRA-AD, zoom on selected regions: [paper](https://www.mdpi.com/2073-8994/18/11/1922)
- EviRef, part area and position checks: [paper](https://arxiv.org/abs/2611.19172)
- LogiCo, a classifier trained on faked part maps: [paper](https://arxiv.org/abs/2606.28688), [code](https://github.com/cnulab/LogiCo)
- Score scaling and combination: [paper](https://arxiv.org/abs/2609.05091)
- Brightness and zoom test for logical defects: [paper](https://arxiv.org/abs/2610.18295)
- MVTec AD 2, small defects at high resolution: [paper](https://link.springer.com/article/10.1007/s11263-026-02743-0)
- High-resolution evaluation traps: [paper](https://arxiv.org/abs/2612.13523)
- FastSAM: [paper](https://arxiv.org/abs/2306.12156), [code](https://github.com/CASIA-IVA-Lab/FastSAM)
- NanoSAM: [code](https://github.com/NVIDIA-AI-IOT/nanosam)
