# Model card — AshReader reference encoder–decoder

| Field | Description |
|---|---|
| Software version | 0.1.0rc1 |
| Task | Pixel-level ink probability estimation |
| Architecture | 2.5D convolutional encoder–decoder with depth channels |
| Trainable parameters | 275,737 |
| Input | Pre-aligned CT tile with 65 depths, selecting central 48 |
| Output | 128 × 128 probability map; segment-level streaming assembles larger maps |
| Runtime | CPU, Python and PyTorch |
| Weights | Separate trusted compatible checkpoint required |

## Intended use

Research into the localization of carbon ink in volumetric scans of carbonized papyri, with independent review of predictions against physical evidence. The reference training recipe is suitable for controlled software reproduction with user-provided, annotated training data.

## Evaluation status

Matched depth-coverage, learned depth-weighting, residual-feature and local profile/ranking comparisons were completed on a previously used development region. A fresh-initialization architecture screen also compared transfer in two directions between previously used scrolls, with matched controls and held-out cohort subsets. No alternative met the predefined promotion criterion, so the fixed-depth reference remains the software candidate. See [Results](RESULTS.md) for verified reference metrics and scope. Independent cross-scroll validation remains pending. A model weight artifact must identify training data provenance, configuration, evaluation protocol and applicable distribution conditions before release.

## Limitations

The model depends on the quality of surface alignment, depth sampling and annotation. Probability maps are uncalibrated unless calibration is evaluated separately, and false positives can arise from papyrus structure and acquisition artifacts. Review [Limitations](LIMITATIONS.md) before interpreting results.

The CPU inference engine's measured numerical parity and throughput are reported separately in [CPU benchmarks](benchmarks/CPU_INFERENCE.md). These engineering findings retain the reference model's scientific performance and limitations.
