# Changelog

## Unreleased — CPU segment inference

- Adds bounded-memory sliding-window inference with overlap blending, configurable ROI, CPU batch and tensor layout.
- Reads local memory-mapped NumPy or unfiltered Zarr v2 arrays with a decoded-chunk cache; streams NPY probabilities or uncompressed grayscale TIFF strips, with SHA-256 completion receipts.
- Provides a configurable Python model adapter, controlled CPU backend benchmark, real-data engineering parity evidence and end-to-end synthetic examples.
- Documents supported formats, memory limits, model-evaluation scope and measured performance.
- Releases the software under the MIT License and documents research-use and warranty limitations.

## 0.1.0rc1 — reference implementation candidate

- Introduces a documented CT tile input contract and reference encoder–decoder.
- Provides training, checkpoint continuation, preprocessing, inference and masked evaluation commands.
- Includes an offline synthetic demonstration, regression tests and scientific-method documentation.
- Defines procedures for separately reviewed data and model artifacts.
- Includes quantitative development benchmarks and figures, including matched reference controls, bidirectional transfer evaluations and the scientific rationale for retaining the reference implementation.
