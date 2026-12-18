# Data contract

AshReader accepts pre-aligned surface-normal CT tiles, stored as NumPy `.npy` arrays. The reference package does not acquire or register CT scans.

| Artifact | Shape | Dtype | Meaning |
|---|---|---|---|
| CT volume | `(65, 128, 128)` | `uint8` | Depth, row, column |
| Ink labels | `(128, 128)` | `uint8` | Binary ink annotation |
| Validity mask | `(128, 128)` | `uint8` | Binary valid supervision |
| Labeled tile | `(67, 128, 128)` | `uint8` | CT depths followed by label and mask |
| Prediction | `(128, 128)` | `float32` | Ink probability |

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
