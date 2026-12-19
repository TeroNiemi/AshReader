# Data contract

AshReader accepts pre-aligned surface-normal CT tiles and surfaces. Training uses NumPy `.npy` tiles; segment inference also accepts local, explicitly addressed Zarr v2 arrays. Raw-scroll acquisition, registration and segmentation are outside the verified pipeline.

| Artifact | Shape | Dtype | Meaning |
|---|---|---|---|
| CT volume | `(65, 128, 128)` | `uint8` | Depth, row, column |
| Ink labels | `(128, 128)` | `uint8` | Binary ink annotation |
| Validity mask | `(128, 128)` | `uint8` | Binary valid supervision |
| Labeled tile | `(67, 128, 128)` | `uint8` | CT depths followed by label and mask |
| Prediction | `(128, 128)` | `float32` | Ink probability |
| Surface volume | `(65, H, W)` | `uint8` | Depth, row, column; NPY or supported local Zarr v2 array |
| Segment prediction | `(H, W)` or ROI shape | `float32` NPY / `uint8` TIFF | Ink probabilities or rounded display intensities |

The validity mask must contain at least one valid pixel. Values outside the mask do not contribute to training or evaluation. Input labels are never supplied as model features.

## Preparation

For already aligned arrays, use `python -m ashreader pack --volume volume.npy --labels labels.npy --mask mask.npy --output tile.npy`.

Training and evaluation accept separate explicit JSON manifests. Relative tile paths are resolved beneath the manifest's directory.

```json
{
  "cohorts": [
    {"id": "training-cohort-a", "tiles": ["tiles/tile_a.npy"]},
    {"id": "training-cohort-b", "tiles": ["tiles/tile_b.npy"]}
  ]
}
```

Arrange disjoint training and evaluation cohorts before writing manifests. Check source provenance, sampling orientation, annotation rights, and alignment before use. The demonstration code generates synthetic fixtures on demand. Distribution of CT data, derived tiles and annotations requires a separately reviewed rights and provenance record.

For streamed segment inference, see the [CPU inference guide](docs/CPU_INFERENCE.md). The reference model requires exactly 65 layers and uses depths `8:56`. The Python adapter can declare a different depth count and patch size for an independently instantiated compatible model. Neither model input includes annotation data.
