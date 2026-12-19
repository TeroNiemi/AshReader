# AshReader

**CT-based ink localization for carbonized Herculaneum papyri**

AshReader provides a reproducible reference implementation for estimating pixel-level ink probabilities from surface-aligned volumetric CT tiles. It implements a compact two-dimensional encoder–decoder with CT depth represented as input channels, masked supervision, and localization-focused evaluation.

![AshReader reference architecture](assets/architecture.svg)

The software is at release-candidate stage. The reference method's software components have been tested, and matched feature and architecture comparisons on development data are complete, including fresh-initialization transfer between two scroll cohorts. The reference remains the release candidate; see [Results](RESULTS.md) for the measured evidence and scope. Trained weights and datasets are distributed separately after review.

## Installation

Python 3.12 is the tested runtime. On an appropriately configured machine with dependencies available, install the package in an isolated environment:

```bash
python -m pip install .
```

See [Reproducibility](REPRODUCIBILITY.md) for versions and source-tree execution. CPU execution is supported.

## Quick start

AshReader uses an explicit input contract. A volume is a `uint8` NumPy array with 65 depth layers of size 128 × 128. For inference, provide a trusted compatible trained checkpoint.

```bash
python -m ashreader predict --volume volume.npy --checkpoint checkpoint.pt --output prediction.npy
```

The output is a floating-point 128 × 128 array of ink probabilities. It requires scientific interpretation and validation before use as evidence of readable ink.

For a complete runnable software demonstration without obtaining research data, follow [the synthetic example](examples/README.md).

## Documentation

| Topic | Document |
|---|---|
| Scientific method and evaluation | [Methodology](METHODOLOGY.md), [Results](RESULTS.md) |
| Data contract and model | [Data](DATA.md), [Model card](MODEL_CARD.md) |
| Running and reproducing workflows | [Reproducibility](REPRODUCIBILITY.md) |
| Scientific scope | [Limitations](LIMITATIONS.md), [References](REFERENCES.md) |
| Software maturity | [Status](STATUS.md), [Roadmap](ROADMAP.md), [Changelog](CHANGELOG.md) |

## Publication and citation

This candidate is prepared for researcher review. Licensing, authorship metadata, data rights, model-weight distribution and any external release require approval by the project owner. The [citation metadata](CITATION.cff) is provisional.
