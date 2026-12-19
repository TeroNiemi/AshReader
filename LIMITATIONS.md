# Limitations

- The reference implementation assumes pre-aligned, consistently oriented 65-depth CT tiles; acquisition, segmentation, surface mapping and community-format conversion are outside the verified input pipeline.
- CT intensity scale, resolution, preservation state, fiber structure and ink distribution can differ across scrolls. A fixed depth window may be sensitive to surface placement.
- Tile-level and pixel-level observations are spatially correlated. High pooled AP can reflect between-tile prevalence and does not by itself establish fine localization. Within-tile metrics and matched evaluations help assess this distinction.
- A development set reused for model selection cannot serve as independent final evidence. Multiple random seeds measure repeatability, while cross-scroll uncertainty requires distinct evaluation scrolls.
- The fresh-initialization transfer comparison excluded each evaluation cohort from the corresponding model's training. It uses two seeds and 256 sampled tiles per previously used cohort; this cannot establish whole-scroll or future-scroll performance.
- Ink probability maps may include false positives and false negatives. The software does not generate or complete letters or text. Any transcription needs independent human and physical evidence.
- Threshold calibration, stitched full-surface inference, external pipeline compatibility and independent scientific performance require further verification.
- Segment inference supports local depth-first uint8 NumPy arrays and unfiltered Zarr v2 arrays with documented compressors. Raw scroll-space unwrapping, Zarr v3, remote streaming, and physical coordinate reconstruction from meshes require additional integration.
- The ring-buffer estimate excludes model activations, the bounded decoder cache and runtime allocations. Memory and throughput figures apply to the explicitly tested data shapes, model and CPU. Inference produces an immutable completion receipt; resuming a partial inference file remains outside the verified scope.
- The configurable model adapter has synthetic 5D-input tests. Direct compatibility or scientific performance of separately released community checkpoints requires their own validation.
