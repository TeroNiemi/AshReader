# CPU segment inference benchmarks

## Controlled backend comparison

The engineering benchmark used the existing frozen RAW48 checkpoint, 64 real CT tiles (32 from Paris 4 and 32 from PHerc. 1667), a fixed sampling seed of 20271219, and equal input data for all backends. Runtime: Windows, Python 3.12.0, PyTorch 2.9.1+cpu, NumPy 2.3.5, 8 intra-op threads, 1 inter-op thread. The machine is a Core Ultra 5 135U CPU. Times are medians of three complete warmed passes with rotating backend order, checkpoint loading excluded. End-to-end timing includes local NPY reads and model inference. Filesystem reads may be cached by the operating system.

| Backend | Median forward (s) | Median read + infer (s) | Tiles/s | Max absolute probability change vs batch 1 |
|---|---:|---:|---:|---:|
| Contiguous, batch 1 | 1.135 | 1.275 | 50.2 | 0 |
| Contiguous, batch 8 | 1.089 | 1.182 | 54.1 | 0.00000042 |
| Channels-last, batch 4 | 1.098 | 1.306 | 49.0 | 0.00000151 |
| Channels-last, batch 8 | 0.966 | 1.068 | 59.9 | 0.00000200 |

The channels-last batch-eight path was selected before the development metric pass using fixed tolerances (maximum probability difference ≤1e-5, mean ≤1e-6) and a ≥5% median speedup with improvement in the majority of aligned repeats. On this machine its end-to-end throughput increased by 10.7% relative to the original contiguous batch-eight computation. The three end-to-end times were 1.034, 1.068 and 1.081 s versus 1.145, 1.182 and 1.196 s. These results apply to the tested hardware and workload.

An independent fixed engineering parity pass over all 316 PHerc. 139 development tiles used the original evaluator and the same frozen checkpoint. The candidate matched the original localization metrics on both pre-existing regions to within 1e-5. The maximum absolute probability change was 3.4869e-6, mean absolute change 2.9633e-7. The original pass took 6.658 s, selected path 6.269 s (one engineering pass; timing also depends on I/O and prior execution).

| Development region | Reference AUC | Selected backend AUC | Reference pooled AP | Selected pooled AP |
|---|---:|---:|---:|---:|
| Search, 225 tiles (87 mixed) | 0.53608855 | 0.53608844 | 0.52274816 | 0.52274811 |
| Check, 91 tiles (43 mixed) | 0.53663232 | 0.53663228 | 0.61854930 | 0.61854926 |

The engineering result preserves the predictions of the reference; it does not establish a new accuracy advantage or independent localization quality. The development regions have been repeatedly used, and the same trained model was applied to both paths. Further scientific evidence is described in [Results](../RESULTS.md).

## Overlapping inference and Zarr caching

Two contiguous 384 × 384 surface mosaics were reconstructed locally from nine existing 128 × 128 CT chunks of each training cohort, selected by fixed first complete 3 × 3 chunk block. Each mosaic was encoded as local Blosc-compressed Zarr v2 with the same CT bytes, and inference used the same reference checkpoint, 25 overlapping windows (stride 64) and channels-last batch-eight. The cache-enabled and cache-disabled paths ran three alternating-order repeats. Local Zarr and NPY probabilities matched within 1e-5; the TIFF pixels matched rounded floating probabilities exactly. Non-overlapping stride128 segment inference also matched the original independent tile predictions within 1e-5.

| Real mosaic | No cache: decoded chunks | 128 MiB cache: decoded chunks | Median seconds, no cache | Median seconds, cache |
|---|---:|---:|---:|---:|
| Paris 4 | 49 | 9 | 0.562 | 0.422 |
| PHerc. 1667 | 49 | 9 | 0.719 | 0.547 |

Both mosaics show 81.6% fewer decoded chunk reads and approximately 24–25% lower elapsed time. The measurement compares the same local inference implementation with caching switched off/on; it is not a benchmark of direct remote object-store I/O. The mosaics are genuine CT data reconstructed into local v2 arrays, rather than a test of every currently hosted community dataset's original metadata or codec. Real source images and derived maps require dataset rights review before distribution.

## Memory scaling

Separate CPU inference processes ran on two synthetic sparse Zarr volumes with equal width 2048 and heights 512 and 4096. Both used the same model, stride 128, batch 8, 8 CPU threads, a 128 MiB cache limit and TIFF row output. Each array had one real synthetic compressed chunk; other chunks read as the fill value. These are engineering fixtures, not scientific benchmarks.

| Surface size | Logical uncompressed input | Windows | Estimated rolling/batch array buffers | Measured peak working set | Runtime |
|---|---:|---:|---:|---:|---:|
| 512 × 2048 | 65 MiB | 64 | 35.1 MiB | 430.1 MiB | 1.22 s |
| 4096 × 2048 | 520 MiB | 512 | 35.1 MiB | 430.1 MiB | 10.58 s |

The estimated array buffers exclude Torch model activations and input cache; the Windows process peak includes its runtime. Increasing the tested surface area eightfold did not materially increase peak working set in these sparse-array runs. Larger widths, dense compressed chunks, different models, cache settings and batch sizes can change resource use. This is measured scaling for the streaming design, not an external-tool memory comparison.

## Thread scaling

With the same 64 real timing tiles and channels-last batch8, three warmed repeats at each thread count yielded 22.3, 33.9, 38.1 and 52.3 tiles/s for 1, 2, 4 and 8 threads respectively (separate timing session). Maximum probability change relative to eight threads was below 1.8e-7. Use `--threads` to balance speed and available CPU on your machine.

## Reproducibility and comparison scope

The final generalized API passed nine unit tests, eight end-to-end synthetic CLI steps and a regression check: all 316 previously computed development probability arrays were bitwise identical on the selected backend, and outputs for both real mosaics matched the preceding NPY and Zarr implementation exactly. The Python adapter was tested with an explicit 64-depth, 256-square, 5D-input synthetic model. Tested optional codec version: NumCodecs 0.17.1; TIFF roundtrip checked with Pillow 13.0.0.

The ordered [timing tile manifest](cpu_tiles.json) records the source segment, original chunk coordinate, local packed-tile SHA-256 and reference checkpoint SHA-256. Reconstruct the indicated 67-plane tiles (65 CT planes, binary ink labels and supervision mask) beneath the manifest directory, in accordance with the dataset's access and distribution terms. Run the exact ordered sample using `--ordered`. The [aggregate machine-readable results](cpu_benchmark_results.json) retain timing replicates, parity metrics, mosaic cache counts and synthetic scaling results without raw CT or prediction arrays.

```bash
python -B -m ashreader benchmark-cpu --manifest benchmarks/cpu_tiles.json \
  --checkpoint checkpoint.pt --output benchmark-run.json --ordered
```

The community's [official ink-detection tutorial](https://scrollprize.org/tutorial5) describes established surface-based inference, overlapping blending and a GPU-oriented workflow. The new tool demonstrates a local, bounded CPU path and model-geometry adapter. Direct timing or accuracy comparison with currently distributed official/community model checkpoints is pending availability of corresponding weights, inputs and a compatible runtime. No claims of superiority to those checkpoints are supported by this benchmark.
