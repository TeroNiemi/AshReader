# Reproducibility

## Runtime

The functional tests ran from the source tree on Windows with Python 3.12.0, PyTorch 2.9.1+cpu, NumPy 2.3.5, scikit-learn 1.8.0, NumCodecs 0.17.1 and Pillow 13.0.0 (TIFF verification). Use the dependency versions in `requirements.txt`; choose the CPU PyTorch distribution appropriate for your platform. Compressed Zarr reads use the optional NumCodecs dependency. Execution is local after dependencies and data are available. Clean-environment package installation remains to be verified.

Install from source with `python -m pip install .`. Alternatively, run directly without installing the project when the dependencies are already available:

```bash
PYTHONPATH=src python -B -m ashreader --help
PYTHONPATH=src python -B -m unittest discover -s tests
```

In Windows PowerShell, set `$env:PYTHONPATH = "src"` for the current shell before the corresponding `python` commands. Use an isolated environment appropriate to your machine. The tests preserve uniquely named generated fixtures in `ashreader-test-artifacts/`; set `ASHREADER_TEST_OUTPUT` to an explicit writable base directory if desired.

## Reference training and inference

Create an explicit training manifest as described in [Data](DATA.md). `configs/reference.json` is a fixed, from-scratch reference recipe with seed, batch sampling, steps, learning rate, gradient cap and augmentation documented. It is an executable reference recipe. Reproducing a reported trained artifact additionally requires its exact data availability, initialization, training configuration and artifact hashes.

```bash
python -B -m ashreader train --manifest train.json --config configs/reference.json --output runs/reference-a
```

The parent output directory must already exist and the attempt directory must be new. Training writes progress and a content-bound manifest, plus versioned checkpoints containing weights, optimizer state, step, example count, PyTorch RNG state and configuration. The paired sampler derives its independent random stream from the seed and current step. A SHA-256 receipt distinguishes a complete checkpoint from an interrupted write. Keep both files together.

Use Ctrl+C or create `stop_requested.txt` in the active attempt directory to request a cooperative stop. The current bounded step completes and a paused checkpoint is written. A new attempt can use the same fixed configuration and manifest to resume:

```bash
python -B -m ashreader train --manifest train.json --config configs/reference.json --output runs/reference-b --resume runs/reference-a/checkpoint_000000020_paused.pt
```

Substitute the actual saved checkpoint. The CLI uses a shared OS-held lock within the output parent to avoid overlapping attempts and checks free-disk reserve. It never replaces existing result files. After an abrupt termination, use only a complete checkpoint with a matching receipt. A time limit applies to each attempt; the fixed optimizer-step budget applies to the complete training recipe.

Use a distinct evaluation manifest and the exact same candidate weights for comparisons:

```bash
python -B -m ashreader evaluate --manifest evaluation.json --checkpoint checkpoint.pt --output metrics.json
```

Record software versions, input hashes, coherent split definitions, preprocessing, seeds, training budgets, checkpoint hashes and complete metrics. For fair comparative results, evaluate identical eligible tiles and use the exact same configuration of the evaluation code. Pooled evaluation retains masked labels and predicted probabilities in memory; plan resource use accordingly.

The [synthetic workflow](examples/README.md) provides a small functional test without research data.

## Segment inference and CPU timing

The [CPU inference guide](docs/CPU_INFERENCE.md) specifies supported input formats, model adapter geometry, reproducible CLI commands, memory controls and output receipts. The [CPU benchmark](benchmarks/CPU_INFERENCE.md) reports paired timing and prediction parity for the frozen reference. A local run can use `benchmark-cpu` with an explicit training-cohort manifest, the same checkpoint and fixed sample seed. The source example covers NPY and Zarr input with NPY and TIFF output, including edge windows.
