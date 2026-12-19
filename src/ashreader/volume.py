"""Read small windows from local uint8 surface volumes without loading the whole array."""
import json
import math
import stat
from collections import OrderedDict
from pathlib import Path

import numpy as np


def _check_path(path):
    """Reject filesystem aliases; a Zarr chunk may not escape its array root."""
    if ".." in path.parts:
        raise ValueError("Parent-directory traversal is unsupported")
    for component in reversed((path, *path.parents)):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Filesystem alias is unsupported: {component}")
    return path


def _shape_dtype(shape, dtype):
    if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("Expected a depth-first surface volume with shape (depth, height, width)")
    if np.dtype(dtype) != np.dtype("u1"):
        raise ValueError("Expected uint8 CT data")


def _bounds(shape, bounds):
    if len(bounds) != 3 or any(not 0 <= lo < hi <= length for (lo, hi), length in zip(bounds, shape, strict=True)):
        raise ValueError("Read window is outside the volume")


class NpyVolume:
    """Memory-mapped, depth-first NPY surface volume."""

    def __init__(self, path):
        self.path = _check_path(Path(path).absolute())
        self._array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        if not isinstance(self._array, np.ndarray):
            raise ValueError("Expected a single NPY array")
        self.shape = self._array.shape
        _shape_dtype(self.shape, self._array.dtype)

    @property
    def cache_bytes(self):
        return 0

    def read(self, bounds):
        _bounds(self.shape, bounds)
        return self._array[tuple(slice(lo, hi) for lo, hi in bounds)]


class ZarrV2Volume:
    """Read-only local Zarr v2 array, with a byte-bounded decoded chunk cache.

    Supports uint8, C/F order, either chunk-key separator, unfiltered raw chunks
    and common NumCodecs compressors. A group must be addressed by its array path.
    """

    COMPRESSORS = {"blosc", "zlib", "gzip", "zstd", "lz4", "bz2"}

    def __init__(self, path, *, cache_bytes=128 * 1024**2, max_chunk_bytes=64 * 1024**2):
        self.path = _check_path(Path(path).absolute())
        if not self.path.is_dir():
            raise ValueError("Expected a local Zarr v2 array directory")
        metadata_path = _check_path(self.path / ".zarray")
        if metadata_path.stat().st_size > 1024**2:
            raise ValueError("Zarr metadata is unexpectedly large")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("zarr_format") != 2 or metadata.get("filters") not in (None, []):
            raise ValueError("Only unfiltered Zarr v2 arrays are supported")
        self.shape = tuple(metadata["shape"])
        _shape_dtype(self.shape, metadata["dtype"])
        self.chunks = tuple(metadata["chunks"])
        if len(self.chunks) != 3 or any(type(n) is not int or n <= 0 for n in self.chunks):
            raise ValueError("Invalid Zarr chunk shape")
        self.chunk_bytes = math.prod(self.chunks)
        if cache_bytes < 0 or max_chunk_bytes <= 0 or self.chunk_bytes > max_chunk_bytes:
            raise ValueError("Zarr chunk exceeds the configured decoded-chunk limit")
        self.order = metadata.get("order", "C")
        self.separator = metadata.get("dimension_separator", ".")
        if self.order not in ("C", "F") or self.separator not in (".", "/"):
            raise ValueError("Unsupported Zarr array order or dimension separator")
        self.fill = metadata.get("fill_value", 0)
        if self.fill is None:
            self.fill = 0
        if type(self.fill) is not int or not 0 <= self.fill <= 255:
            raise ValueError("Invalid uint8 Zarr fill value")
        self.codec = None
        compressor = metadata.get("compressor")
        if compressor is not None:
            if not isinstance(compressor, dict) or compressor.get("id") not in self.COMPRESSORS:
                raise ValueError("Unsupported Zarr compressor")
            try:
                from numcodecs import get_codec
            except ImportError as exc:
                raise ValueError("Compressed Zarr input requires the optional numcodecs dependency") from exc
            self.codec = get_codec(compressor)
        self.cache_limit = cache_bytes
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self.chunks_read = 0
        self.cache_hits = 0

    @property
    def cache_bytes(self):
        return self._cache_bytes

    def _chunk_path(self, coordinate):
        if self.separator == ".":
            return self.path / ".".join(map(str, coordinate))
        return self.path.joinpath(*(str(n) for n in coordinate))

    def _load_chunk(self, coordinate):
        if coordinate in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(coordinate)
            return self._cache[coordinate]
        path = self._chunk_path(coordinate)
        try:
            _check_path(path)
            if not path.is_file():
                raise ValueError("Zarr chunk is not a regular file")
            if path.stat().st_size > 2 * self.chunk_bytes + 1024**2:
                raise ValueError("Encoded Zarr chunk exceeds the supported size limit")
            encoded = path.read_bytes()
        except FileNotFoundError:
            # Missing chunks are the fill value; existing parent directories
            # still have to be genuine directories, never aliases.
            for parent in path.parents:
                if parent.exists():
                    _check_path(parent)
                    break
            return None
        self.chunks_read += 1
        decoded = encoded if self.codec is None else self.codec.decode(encoded)
        array = np.frombuffer(decoded, dtype=np.uint8)
        if array.size != self.chunk_bytes:
            raise ValueError(f"Unexpected decoded Zarr chunk size: {path.name}")
        array = array.reshape(self.chunks, order=self.order)
        if array.nbytes <= self.cache_limit:
            while self._cache_bytes + array.nbytes > self.cache_limit:
                _, oldest = self._cache.popitem(last=False)
                self._cache_bytes -= oldest.nbytes
            self._cache[coordinate] = array
            self._cache_bytes += array.nbytes
        return array

    def read(self, bounds):
        _bounds(self.shape, bounds)
        result = np.full(tuple(hi - lo for lo, hi in bounds), self.fill, dtype=np.uint8)
        ranges = [range(lo // size, (hi - 1) // size + 1) for (lo, hi), size in zip(bounds, self.chunks, strict=True)]
        for z in ranges[0]:
            for y in ranges[1]:
                for x in ranges[2]:
                    coordinate = (z, y, x)
                    chunk = self._load_chunk(coordinate)
                    if chunk is None:
                        continue
                    source, destination = [], []
                    for i, size, (lo, hi) in zip(coordinate, self.chunks, bounds, strict=True):
                        origin = i * size
                        start, stop = max(lo, origin), min(hi, origin + size)
                        source.append(slice(start - origin, stop - origin))
                        destination.append(slice(start - lo, stop - lo))
                    result[tuple(destination)] = chunk[tuple(source)]
        return result


def open_volume(path, *, cache_bytes=128 * 1024**2, max_chunk_bytes=64 * 1024**2):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return NpyVolume(path)
    return ZarrV2Volume(path, cache_bytes=cache_bytes, max_chunk_bytes=max_chunk_bytes)
