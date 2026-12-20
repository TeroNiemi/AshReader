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

## Source attribution and permissions

The reported research uses surface-aligned CT inputs and ink annotations from the Vesuvius Challenge ink-labels collection, including PHerc. Paris. 4, PHerc. 1667 and PHerc. 139. Scroll annotations are research labels, and their provenance and uncertainty should be considered when interpreting metrics. The historical local acquisition path identifies the Vesuvius Challenge collection; its exact release revision and underlying scan-by-scan licensing have not been independently established.

- See the [official curated dataset documentation](https://scrollprize.org/data_datasets) and [dataset citation guidance](https://scrollprize.org/data#how-to-cite).
- The general data portal lists CC BY-NC 4.0 with asset-specific exceptions, and the ink-labels documentation directs users to the [data-server license](https://dl.ash2txt.org/LICENSE.txt). Verify the terms applicable to each specific artifact and authorization before any redistribution, including derived CT imagery or annotated masks.
- Cite the Vesuvius Challenge data source and the EduceLab-Scrolls dataset where applicable, as described in [References](REFERENCES.md). Obtain written authorization before releasing any discovery of previously hidden text or related code subject to the data agreement.

The AshReader MIT license applies to original project software and its associated documentation. The repository provides aggregate evaluation results, software and synthetic examples; it does not distribute CT tiles, ink annotations, real prediction images or trained weights. Reproducing the real-data benchmark requires independent access to the relevant inputs and compatible checkpoint. The repository makes no claim that any hidden text has been newly recovered.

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
