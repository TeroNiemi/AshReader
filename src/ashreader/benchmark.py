"""Reproducible CPU backend timing on explicit aligned CT tiles."""
import random
import statistics
import time

import numpy as np
import torch

from .data import load_labeled
from .inference import predict_batch, prepare_model
from .model import DEPTH_START, DEPTH_STOP
from .training import load_model


VARIANTS = (("reference_batch1", 1, "contiguous"), ("reference_batch8", 8, "contiguous"),
            ("channels_last_batch8", 8, "channels_last"), ("channels_last_batch4", 4, "channels_last"))


def select_tiles(groups, per_cohort, seed):
    if type(per_cohort) is not int or per_cohort < 1:
        raise ValueError("Tiles per cohort must be positive")
    rng = random.Random(seed)
    selected = []
    for name in sorted(groups):
        paths = sorted(groups[name], key=str)
        if len(paths) < per_cohort:
            raise ValueError(f"Not enough tiles in cohort {name}")
        selected.extend(rng.sample(paths, per_cohort))
    return selected


@torch.no_grad()
def reference_forward(model, batch):
    return model(torch.from_numpy(np.ascontiguousarray(batch)).float()).sigmoid().numpy()


def read_batch(paths):
    return np.stack([load_labeled(path)[DEPTH_START:DEPTH_STOP] for path in paths])


def benchmark_cpu(checkpoint, paths, *, repeats=3, poll=lambda: None):
    """Time fixed CPU backends and select a numerically compatible default.

    Checkpoint loading/warm-up is not timed. Reference paths use the original
    no-grad contiguous forward. Each repeat cyclically rotates backend order.
    """
    if len(paths) < 8 or repeats < 3:
        raise ValueError("Benchmark requires at least eight tiles and three repeats")
    data = read_batch(paths)
    models = {name: prepare_model(load_model(checkpoint), layout) for name, _, layout in VARIANTS}

    def forward(name, layout, batch):
        if layout == "contiguous":
            return reference_forward(models[name], batch)
        return predict_batch(models[name], batch, layout)

    def run(name, batch_size, layout, include_io):
        predictions = []
        started = time.perf_counter()
        for start in range(0, len(paths), batch_size):
            poll()
            end = min(start + batch_size, len(paths))
            batch = read_batch(paths[start:end]) if include_io else data[start:end]
            predictions.append(forward(name, layout, batch))
        merged = np.concatenate(predictions)
        if merged.shape != (len(paths), 128, 128) or not np.isfinite(merged).all():
            raise ValueError("Invalid benchmark predictions")
        return time.perf_counter() - started, merged

    for name, batch_size, layout in VARIANTS:
        poll()
        forward(name, layout, data[:batch_size])
        forward(name, layout, data[:batch_size])
    _, reference = run(*VARIANTS[0], include_io=False)
    timings = {name: {"forward_seconds": [], "end_to_end_seconds": [], "max_probability_error": 0.,
                      "mean_probability_error": 0.} for name, _, _ in VARIANTS}
    for repeat in range(repeats):
        shift = repeat % len(VARIANTS)
        for name, batch_size, layout in VARIANTS[shift:] + VARIANTS[:shift]:
            for include_io in (False, True):
                seconds, predictions = run(name, batch_size, layout, include_io)
                row = timings[name]
                row["end_to_end_seconds" if include_io else "forward_seconds"].append(seconds)
                delta = np.abs(predictions - reference)
                row["max_probability_error"] = max(row["max_probability_error"], float(delta.max()))
                row["mean_probability_error"] = max(row["mean_probability_error"], float(delta.mean()))
    for name, batch_size, layout in VARIANTS:
        row = timings[name]
        row.update(batch_size=batch_size, layout=layout,
                   median_forward_seconds=statistics.median(row["forward_seconds"]),
                   median_end_to_end_seconds=statistics.median(row["end_to_end_seconds"]))
        row["tiles_per_second"] = len(paths) / row["median_end_to_end_seconds"]
        row["compatible"] = row["max_probability_error"] <= 1e-5 and row["mean_probability_error"] <= 1e-6
    baseline = timings["reference_batch8"]
    if not baseline["compatible"]:
        raise ValueError("Reference batching did not satisfy the numerical parity tolerance")
    for row in timings.values():
        row["speedup_vs_reference_batch8"] = baseline["median_end_to_end_seconds"] / row["median_end_to_end_seconds"]
    candidates = [(name, row) for name, row in timings.items() if row["compatible"] and
                  row["speedup_vs_reference_batch8"] >= 1.05 and
                  sum(a < b for a, b in zip(row["end_to_end_seconds"], baseline["end_to_end_seconds"], strict=True)) > repeats / 2]
    best = min(candidates, key=lambda pair: pair[1]["median_end_to_end_seconds"])[0] if candidates else "reference_batch8"
    return {"tiles": len(paths), "repeats": repeats, "threads": torch.get_num_threads(),
            "variants": timings, "selected": best, "selection": "Parity and at least 5% median speedup, faster in majority of repeats; otherwise reference batch 8"}
