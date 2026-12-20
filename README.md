# AshReader

**CPU-first ink localization for surface-aligned Herculaneum papyrus CT**

AshReader provides a reproducible 2.5D reference ink detector and a streaming CPU inference engine for flattened CT surface volumes. The engine reads local NumPy or Zarr v2 arrays in overlapping windows, batches model predictions, blends them into a probability map, and writes rows incrementally to NPY or TIFF. It supports a region of interest and a configurable, byte-bounded decoded Zarr chunk cache.

The software is a release candidate for researcher review. A compatible trained checkpoint is required for scientific predictions. The model's ability to generalize across scrolls remains limited and is documented in [Results](RESULTS.md).

## Measured CPU performance

![CPU throughput, Zarr chunk caching, and synthetic memory scaling benchmarks](assets/cpu_inference_benchmarks.svg)

| Benchmark | Reference | CPU segment workflow |
|---|---:|---:|
| Matched RAW48 inference on 64 real CT tiles | 54.1 tiles/s | 59.9 tiles/s |
| Decoded Zarr chunks per 25-window real mosaic | 49, cache disabled | 9, cache enabled |
| Probability parity on 316 development tiles | Same frozen checkpoint | Maximum absolute error 0.00000349 |

On the tested Windows CPU, channels-last batching increased throughput by 10.7% relative to the contiguous batch-eight reference. Local chunk caching reduced decoding operations by 81.6% on both tested CT mosaics. The synthetic scaling experiment measured approximately 430 MiB peak process working set for surfaces differing eightfold in logical area. See [CPU benchmarks](benchmarks/CPU_INFERENCE.md) for controlled comparisons, exact conditions and limitations.

## Quick start

Python 3.12 is the tested runtime. With the appropriate CPU PyTorch environment available, install the package:

```bash
python -m pip install .
```

For compressed local Zarr v2 arrays, use the optional codec dependency:

```bash
python -m pip install '.[zarr]'
```

Infer on a pre-aligned 65-depth NumPy surface volume or explicit Zarr v2 array directory. Supply a trusted compatible checkpoint. The output is a floating-point probability array or display TIFF, with a SHA-256 completion receipt.

```bash
python -m ashreader predict-segment --volume surface.zarr/0 --checkpoint checkpoint.pt --output ink.tif
```

To limit processing to an explicit area, set `--roi Y0 Y1 X0 X1` (half-open bounds, in surface pixels). The default uses eight CPU threads, eight windows per batch, stride 64 and channels-last layout. The [segment inference guide](docs/CPU_INFERENCE.md) covers supported formats, memory limits, model adapters, TIFF/NPY output, benchmarking and interruption.

The [synthetic example](examples/README.md) runs end-to-end without research data or pretrained weights. Its outputs verify functionality and carry no scientific performance interpretation.

## Model and scientific evaluation

![AshReader reference architecture](assets/architecture.svg)

The reference encoder–decoder takes the central 48 CT depths, using masked supervision for training. The streaming engine also has a Python adapter for independently instantiated models with explicit 4D or 5D tensor input and a 2D prediction. Model accuracy must be established separately from engineering throughput.

## Documentation

| Topic | Document |
|---|---|
| CPU inference and compatible surface-volume formats | [Inference guide](docs/CPU_INFERENCE.md), [Data contract](DATA.md) |
| Measured engineering and scientific evidence | [CPU benchmarks](benchmarks/CPU_INFERENCE.md), [Results](RESULTS.md) |
| Training, inference and replication | [Methodology](METHODOLOGY.md), [Reproducibility](REPRODUCIBILITY.md), [Examples](examples/README.md) |
| Scope of model and software | [Model card](MODEL_CARD.md), [Limitations](LIMITATIONS.md), [Status](STATUS.md) |
| Community resources and development | [References](REFERENCES.md), [Roadmap](ROADMAP.md), [Changelog](CHANGELOG.md) |

## Research use and disclaimer

AshReader is experimental research software provided as is, without warranties to the extent permitted by applicable law. Users are responsible for their use and independent validation of results. See the [disclaimer](DISCLAIMER.md) for the full warranty and liability notice.

## Publication and citation

AshReader source code and associated software documentation are released under the [MIT License](LICENSE) (Copyright © 2026 Tero Niemi). Citation metadata remains pending final author review. Research data attribution and access terms are documented in [Data](DATA.md) and [References](REFERENCES.md). Dataset and model-weight distribution require separate provenance and rights review. Scientific predictions need evaluation and human interpretation before use as evidence of readable ink. See [citation information](CITATION.cff).
