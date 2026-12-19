"""CPU-batched, overlapping surface inference with streamed output rows."""
import hashlib
import json
import math
import os
import shutil
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .model import DEPTH_START, DEPTH_STOP

TILE = 128
DEPTH = DEPTH_STOP - DEPTH_START


@dataclass(frozen=True)
class InferenceGeometry:
    """Explicit adapter contract for a pre-instantiated surface ink model.

    Models may consume (N,D,Y,X) or (N,1,D,Y,X) and must return an (N,Y,X)
    or (N,1,Y,X) tensor. The default describes the AshReader reference.
    """

    volume_depth: int = 65
    depth_start: int = DEPTH_START
    depth_stop: int = DEPTH_STOP
    patch_size: int = TILE
    input_3d: bool = False
    output_logits: bool = True

    def __post_init__(self):
        values = (self.volume_depth, self.depth_start, self.depth_stop, self.patch_size)
        if any(type(n) is not int for n in values) or not 0 <= self.depth_start < self.depth_stop <= self.volume_depth:
            raise ValueError("Invalid model depth geometry")
        if not 1 <= self.patch_size <= 512 or type(self.input_3d) is not bool or type(self.output_logits) is not bool:
            raise ValueError("Patch size must be 1–512 and adapter flags must be booleans")

    @property
    def depth(self):
        return self.depth_stop - self.depth_start

    def validate_volume(self, shape):
        if len(shape) != 3 or shape[0] != self.volume_depth:
            raise ValueError(f"Model requires exactly {self.volume_depth} volume depth layers")


REFERENCE_GEOMETRY = InferenceGeometry()


def window_starts(length, stride, tile_size=TILE):
    if length <= 0 or not 1 <= stride <= tile_size:
        raise ValueError("Length must be positive and stride must not exceed the patch size")
    last = max(0, length - tile_size)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def blend_window(stride, tile_size=TILE):
    if stride == tile_size:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    window = np.hanning(tile_size).astype(np.float32)
    return np.maximum(np.outer(window, window), np.float32(0.001))


def prepare_model(model, layout, *, geometry=REFERENCE_GEOMETRY):
    if layout not in ("contiguous", "channels_last"):
        raise ValueError("Unsupported CPU tensor layout")
    if geometry.input_3d and layout != "contiguous":
        raise ValueError("5D model adapters currently require contiguous layout")
    memory_format = torch.channels_last if layout == "channels_last" else torch.contiguous_format
    return model.cpu().eval().to(memory_format=memory_format)


@torch.inference_mode()
def predict_batch(model, batch, layout="contiguous", *, geometry=REFERENCE_GEOMETRY):
    tile = geometry.patch_size
    if batch.dtype != np.uint8 or batch.ndim != 4 or batch.shape[1:] != (geometry.depth, tile, tile):
        raise ValueError("Input batch does not match the model depth and patch geometry")
    if layout not in ("contiguous", "channels_last") or (geometry.input_3d and layout != "contiguous"):
        raise ValueError("Unsupported layout for the given model input geometry")
    memory_format = torch.channels_last if layout == "channels_last" else torch.contiguous_format
    x = torch.from_numpy(np.ascontiguousarray(batch)).to(dtype=torch.float32, memory_format=memory_format)
    value = model(x[:, None] if geometry.input_3d else x)
    if not isinstance(value, torch.Tensor):
        raise ValueError("Adapter model must return a tensor")
    if value.ndim == 4 and value.shape[1] == 1:
        value = value[:, 0]
    prediction = (value.sigmoid() if geometry.output_logits else value).float().cpu().numpy()
    if prediction.shape != (len(batch), tile, tile) or not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1:
        raise ValueError("Invalid ink predictions")
    return prediction


def _read_tile(volume, y, x, height, width, geometry):
    tile = geometry.patch_size
    crop = volume.read(((geometry.depth_start, geometry.depth_stop), (y, y + height), (x, x + width)))
    if height < tile or width < tile:
        crop = np.pad(crop, ((0, 0), (0, tile - height), (0, tile - width)), mode="edge")
    return crop


def _ring_spans(start, length, tile_size):
    """Yield source and destination row intervals for a patch-height ring."""
    first = start % tile_size
    count = min(length, tile_size - first)
    yield slice(0, count), slice(first, first + count)
    if count < length:
        yield slice(count, length), slice(0, length - count)


def array_buffer_estimate(width, batch_size, geometry=REFERENCE_GEOMETRY):
    """Explicit array buffers, excluding network activations and input cache."""
    tile = geometry.patch_size
    return 4 * tile * width * 4 + batch_size * tile**2 * (geometry.depth * 5 + 8) + tile**2 * 8


def infer_rows(volume, model, write_rows, *, roi=None, stride=64, batch_size=8,
               layout="channels_last", max_buffer_bytes=256 * 1024**2,
               geometry=REFERENCE_GEOMETRY, poll=lambda: None, progress=lambda *_: None):
    """Write normalized probability rows in order, retaining at most a patch-height ring.

    The array-buffer estimate covers rolling accumulators, patch buffers and
    blend/flush arrays. Input-reader cache, decoder scratch and Torch network
    activations are separately bounded by chunk and batch limits.
    """
    geometry.validate_volume(volume.shape)
    tile = geometry.patch_size
    if not 1 <= batch_size <= 16 or not 1 <= stride <= tile:
        raise ValueError("Batch size must be 1–16 and stride must not exceed the patch size")
    if layout not in ("contiguous", "channels_last") or (geometry.input_3d and layout != "contiguous"):
        raise ValueError("Unsupported layout for the given model input geometry")
    _, full_height, full_width = volume.shape
    y0, y1, x0, x1 = roi or (0, full_height, 0, full_width)
    if not (0 <= y0 < y1 <= full_height and 0 <= x0 < x1 <= full_width):
        raise ValueError("ROI must lie inside the surface volume")
    height, width = y1 - y0, x1 - x0
    # Two persistent float rings, one flush buffer, one conservative scratch
    # buffer, uint8 and float patch inputs, output and tile blend arrays.
    buffer_estimate = array_buffer_estimate(width, batch_size, geometry)
    if buffer_estimate > max_buffer_bytes:
        raise ValueError("Array buffers exceed the limit; choose a narrower ROI or smaller batch")
    ys, xs = window_starts(height, stride, tile), window_starts(width, stride, tile)
    accumulation = np.zeros((tile, width), dtype=np.float32)
    coverage = np.zeros_like(accumulation)
    window = blend_window(stride, tile)
    batch = np.empty((batch_size, geometry.depth, tile, tile), dtype=np.uint8)
    completed = 0
    total = len(ys) * len(xs)
    for row_index, y in enumerate(ys):
        h = min(tile, height - y)
        for start in range(0, len(xs), batch_size):
            poll()
            columns = xs[start:start + batch_size]
            for i, x in enumerate(columns):
                w = min(tile, width - x)
                batch[i] = _read_tile(volume, y0 + y, x0 + x, h, w, geometry)
            predictions = predict_batch(model, batch[:len(columns)], layout, geometry=geometry)
            for prediction, x in zip(predictions, columns, strict=True):
                w = min(tile, width - x)
                for source, destination in _ring_spans(y, h, tile):
                    weights = window[source, :w]
                    accumulation[destination, x:x + w] += prediction[source, :w] * weights
                    coverage[destination, x:x + w] += weights
            completed += len(columns)
            progress(completed, total)
        next_y = ys[row_index + 1] if row_index + 1 < len(ys) else height
        for _, destination in _ring_spans(y, next_y - y, tile):
            poll()
            if not np.all(coverage[destination] > 0):
                raise RuntimeError("An output pixel has no overlapping prediction")
            write_rows(accumulation[destination] / coverage[destination])
            accumulation[destination].fill(0)
            coverage[destination].fill(0)
    return {"shape": [height, width], "roi": [y0, y1, x0, x1], "windows": total,
            "array_buffer_estimate_bytes": buffer_estimate}


class NpyRowWriter:
    """Sequential little-endian float32 NPY output."""

    def __init__(self, handle, shape):
        self.handle = handle
        self.shape = shape
        self.rows = 0
        np.lib.format.write_array_header_2_0(handle, {"descr": "<f4", "fortran_order": False, "shape": shape})

    def write(self, probabilities):
        self._check(probabilities)
        self.handle.write(np.asarray(probabilities, dtype="<f4", order="C").tobytes())
        self.rows += probabilities.shape[0]

    def _check(self, probabilities):
        if probabilities.ndim != 2 or probabilities.shape[1] != self.shape[1] or self.rows + probabilities.shape[0] > self.shape[0]:
            raise ValueError("Unexpected output row shape or count")


class TiffRowWriter(NpyRowWriter):
    """Baseline little-endian uncompressed grayscale TIFF, written row-wise.

    Classic TIFF offsets are 32-bit; larger outputs should use NPY or a ROI.
    Probabilities are rounded to the nearest 8-bit display intensity.
    """

    def __init__(self, handle, shape):
        self.handle = handle
        self.shape = shape
        self.rows = 0
        height, width = shape
        rows_per_strip = min(TILE, height)
        counts = [min(rows_per_strip, height - row) * width for row in range(0, height, rows_per_strip)]
        strips = len(counts)
        # Strip offsets and byte counts are known before writing any pixels.
        table_start = 8 + 2 + 12 * 11 + 4
        data_start = table_start + (8 * strips if strips > 1 else 0)
        if data_start + height * width >= 2**32:
            raise ValueError("Output exceeds classic TIFF limits; use NPY or a smaller ROI")
        offsets = [data_start + row * width for row in range(0, height, rows_per_strip)]
        tags = [(256, 4, 1, width), (257, 4, 1, height), (258, 3, 1, 8), (259, 3, 1, 1),
                (262, 3, 1, 1), (273, 4, strips, table_start if strips > 1 else offsets[0]),
                (277, 3, 1, 1), (278, 4, 1, rows_per_strip),
                (279, 4, strips, table_start + 4 * strips if strips > 1 else counts[0]),
                (284, 3, 1, 1), (339, 3, 1, 1)]
        self.handle.write(struct.pack("<2sHIH", b"II", 42, 8, len(tags)))
        for tag, kind, count, value in tags:
            self.handle.write(struct.pack("<HHII", tag, kind, count, value))
        self.handle.write(struct.pack("<I", 0))
        if strips > 1:
            self.handle.write(struct.pack(f"<{strips}I", *offsets))
            self.handle.write(struct.pack(f"<{strips}I", *counts))

    def write(self, probabilities):
        self._check(probabilities)
        pixels = np.rint(np.clip(probabilities, 0, 1) * 255).astype(np.uint8)
        self.handle.write(pixels.tobytes())
        self.rows += probabilities.shape[0]


def predict_segment(volume, model, output, *, roi=None, stride=64, batch_size=8,
                    layout="channels_last", max_buffer_bytes=256 * 1024**2,
                    geometry=REFERENCE_GEOMETRY, poll=lambda: None, progress=lambda *_: None, provenance=None):
    """Create a new prediction and a completion receipt; interrupted output is preserved."""
    output = Path(output)
    receipt = output.with_name(output.name + ".receipt.json")
    suffix = output.suffix.lower()
    if suffix not in (".npy", ".tif", ".tiff"):
        raise ValueError("Output must be NPY or TIFF")
    if output.exists() or receipt.exists():
        raise FileExistsError("Output or its receipt already exists")
    geometry.validate_volume(volume.shape)
    _, full_height, full_width = volume.shape
    y0, y1, x0, x1 = roi or (0, full_height, 0, full_width)
    if not (0 <= y0 < y1 <= full_height and 0 <= x0 < x1 <= full_width):
        raise ValueError("ROI must lie inside the surface volume")
    shape = (y1 - y0, x1 - x0)
    if not 1 <= batch_size <= 16 or not 1 <= stride <= geometry.patch_size:
        raise ValueError("Batch size must be 1–16 and stride must not exceed the patch size")
    if array_buffer_estimate(shape[1], batch_size, geometry) > max_buffer_bytes:
        raise ValueError("Array buffers exceed the limit; choose a narrower ROI or smaller batch")
    needed = math.prod(shape) * (4 if suffix == ".npy" else 1)
    if shutil.disk_usage(output.parent).free < needed + 10 * 1024**3:
        raise OSError("Insufficient space for output and 10 GiB reserve")
    strip_count = math.ceil(shape[0] / TILE)
    if suffix != ".npy" and needed + 146 + (8 * strip_count if strip_count > 1 else 0) >= 2**32:
        raise ValueError("Output exceeds classic TIFF limits; use NPY or a smaller ROI")
    started = time.monotonic()
    prepare_model(model, layout, geometry=geometry)
    with output.open("xb") as handle:
        writer = NpyRowWriter(handle, shape) if suffix == ".npy" else TiffRowWriter(handle, shape)
        stats = infer_rows(volume, model, writer.write, roi=roi, stride=stride, batch_size=batch_size,
                           layout=layout, max_buffer_bytes=max_buffer_bytes, geometry=geometry, poll=poll, progress=progress)
        if writer.rows != shape[0]:
            raise RuntimeError("Prediction output is incomplete")
        handle.flush()
        os.fsync(handle.fileno())
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    stats.update(status="complete", elapsed_seconds=time.monotonic() - started, output_sha256=digest,
                 output_bytes=output.stat().st_size, layout=layout, batch_size=batch_size, stride=stride,
                 cache_bytes=volume.cache_bytes, input_shape=list(volume.shape),
                 source_kind=type(volume).__name__, chunks_read=getattr(volume, "chunks_read", None),
                 cache_hits=getattr(volume, "cache_hits", None), max_buffer_bytes=max_buffer_bytes,
                 geometry=asdict(geometry), provenance=provenance or {})
    with receipt.open("x", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    return stats
