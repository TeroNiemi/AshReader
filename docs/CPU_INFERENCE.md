# CPU segment inference

AshReader's inference engine operates on a local surface-aligned CT volume. It reads only the needed depth and spatial intervals, predicts overlapping fixed-size windows, and blends the probabilities with a strictly positive Hann window. Finalized rows are written incrementally; a ring retains only a patch-height band of accumulated scores and weights.

## Input and output

| Format | Contract |
|---|---|
| NumPy `.npy` | Memory-mapped uint8 array, depth-first `(65, H, W)` for the reference model |
| Local Zarr v2 array | Same uint8 logical shape; C/F order, `.` or `/` chunk separators; unfiltered raw chunks and common NumCodecs compressors |
| NPY output | Float32 `(H, W)` probabilities in `[0, 1]` |
| TIFF output | Uncompressed 8-bit grayscale, sequential strips, rounded probability intensities |

For a multiscale Zarr group, point directly to the desired v2 array, for example `surface.zarr/0`. Confirm that its axis order is depth, row, column and its depth sampling matches the model checkpoint. The tool does not interpret OME axes, fetch remote chunks, read Zarr v3, or unroll raw scroll volumes. Classic TIFF is limited to 32-bit file offsets; NPY or a smaller region is appropriate for larger predictions.

The reference CLI expects exactly 65 depth layers and uses indices `8:56`. It rejects unexpected layer counts. Labels and masks are excluded from inference. The output receipt records input shape, ROI, checkpoint SHA-256, geometry, runtime, batch, layout, cache statistics and output SHA-256. For ROI output, the top-left origin is the recorded ROI offset in the input array; TIFF carries no physical mesh coordinates by itself.

## Run on a whole surface or region

```bash
python -B -m ashreader predict-segment \
  --volume surface.zarr/0 --checkpoint checkpoint.pt --output ink.tif
```

```bash
python -B -m ashreader predict-segment \
  --volume surface.npy --checkpoint checkpoint.pt --output region.npy \
  --roi 100 900 200 1400 --threads 4 --batch-size 4
```

Choose a new output path and existing parent directory. ROI arguments are half-open row and column coordinates. Predictions at the boundary of the selected region are edge-padded where a smaller patch is necessary; ROI predictions can differ from a crop of an entire segment because the window context changes.

| Option | Default | Purpose |
|---|---:|---|
| `--stride` | 64 | Window step in pixels, from 1 to 128 for the reference |
| `--batch-size` | 8 | Number of windows per model call, from 1 to 16 |
| `--threads` | 8 | PyTorch intra-op CPU threads, from 1 to 8 |
| `--layout` | `channels_last` | Selected on local timing; `contiguous` is also available |
| `--cache-mib` | 128 | Decoded Zarr chunk cache limit; zero disables cache |
| `--max-chunk-mib` | 64 | Refuse larger decoded chunks |
| `--max-buffer-mib` | 256 | Limit the estimated input batch and rolling array buffers |
| `--max-seconds` | none | Optional cooperative deadline |
| `--stop-file` | none | An optional marker path that requests a cooperative stop |

The array-buffer limit excludes model activations, the Zarr cache, transient codec allocations and other runtime memory. Reduce the region width, batch or cache if necessary. Outputs require a 10 GiB disk reserve. On interruption, a partial output is preserved without a completion receipt; restart with a fresh output name. Full exact continuation of partially written inference outputs is outside the current implementation. Training checkpoints retain their separate resume procedure.

## Python model adapter

Researchers with an independently instantiated PyTorch surface model can reuse the engine. Supply the actual depth range, patch size, input rank and output interpretation. The model must accept a normalized or raw tensor according to its own preprocessing implementation: the engine passes the original uint8 CT values converted to float32, with no external model-specific normalization. A model wrapper can implement its native normalization or unwrap its prediction head.

```python
from ashreader.inference import InferenceGeometry, predict_segment
from ashreader.volume import open_volume

# model: an already instantiated, trusted PyTorch module
geometry = InferenceGeometry(
    volume_depth=64, depth_start=0, depth_stop=64, patch_size=256,
    input_3d=True, output_logits=True,
)
volume = open_volume("surface.zarr/0", cache_bytes=128 * 1024**2)
predict_segment(volume, model, "prediction.tif", geometry=geometry,
                stride=128, batch_size=2, layout="contiguous")
```

The adapter contract is `(N,D,Y,X)` or `(N,1,D,Y,X)` in, a tensor of size `(N,Y,X)` or `(N,1,Y,X)` out. Patch sizes up to 512 are supported with the documented buffer limits. The caller configures CPU threads; the provided CLI configures eight by default. Synthetic testing covers 5D model input with a 64-layer, 256-square patch. Compatibility and scientific results with a particular external trained model require a separate validation. The adapter does not load external model code or weights.

## Benchmark a local CPU

```bash
python -B -m ashreader benchmark-cpu --manifest benchmark.json \
  --checkpoint checkpoint.pt --output cpu-benchmark.json --tiles-per-cohort 32
```

The manifest uses the same explicit labeled tile format as [data preparation](../DATA.md). Benchmarking reads only the CT input slices for prediction and times fixed contiguous and channels-last backends with identical checkpoint/data. It reports throughput, probability parity and the selected local backend over three warmed repeats. Use `--ordered` to benchmark every listed tile in the manifest's exact order instead of sampling. Choose a new output filename for each experiment. See [CPU benchmarks](../benchmarks/CPU_INFERENCE.md).

## Software verification

Run the [synthetic example](../examples/README.md) to create a valid NPY and Zarr v2 test segment and train a two-step demonstration checkpoint. The reference checkpoint is not bundled. Synthetic outputs are functional tests, and realistic scientific evaluation requires appropriate trusted weights, aligned CT, and independent physical evidence.
