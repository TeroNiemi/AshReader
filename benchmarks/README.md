# Scientific benchmarks

The [CPU inference benchmarks](CPU_INFERENCE.md) report matched throughput, numerical parity, real-mosaic Zarr cache measurements and synthetic memory scaling. The [ordered timing manifest](cpu_tiles.json) and [aggregate results](cpu_benchmark_results.json) provide reproducible benchmark metadata.

The [development result](../RESULTS.md) reports the reference controls and completion of the matched depth comparison. The [reference figure](../assets/development_reference.svg) illustrates both within-tile AUC and pooled average precision against the tile-constant control. Exact benchmark manifests, weights and configuration require separate provenance and distribution review. Add only validated comparisons with explicit data eligibility, matched controls, complete uncertainty and material limitations. Synthetic demonstration results are functional checks and are not benchmark scores.

The [cross-scroll reference figure](../assets/scroll_holdout_reference.svg) summarizes the fresh-initialization, two-direction development evaluation. The held-out cohorts were previously used in research; they were excluded from the respective models' training.
