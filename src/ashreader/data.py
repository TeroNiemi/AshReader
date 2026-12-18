"""Explicit, pre-aligned NumPy tile input and cohort manifests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .model import DEPTH_START, DEPTH_STOP


def load_array(path):
    return np.load(path, allow_pickle=False)


def validate_volume(volume):
    if volume.dtype != np.uint8 or volume.shape != (65, 128, 128):
        raise ValueError("Expected a uint8 volume with shape (65, 128, 128)")
    return volume


def pack_tile(volume, labels, mask):
    validate_volume(volume)
    for array in (labels, mask):
        if array.dtype != np.uint8 or array.shape != (128, 128) or array.max() > 1:
            raise ValueError("Labels and mask must be binary uint8 arrays of shape (128, 128)")
    if not mask.any():
        raise ValueError("Supervision mask must contain at least one valid pixel")
    return np.concatenate([volume, labels[None], mask[None]])


def load_labeled(path):
    array = load_array(path)
    if array.dtype != np.uint8 or array.shape != (67, 128, 128):
        raise ValueError(f"Invalid labeled tile: {path.name}")
    if array[65:].max() > 1 or not array[66].any():
        raise ValueError(f"Invalid labels or mask: {path.name}")
    return array


def input_tensor(volume):
    return torch.from_numpy(validate_volume(volume)[DEPTH_START:DEPTH_STOP].copy()).float()


def sample_batch(paths, rng=None, depth_jitter=0):
    rows = []
    for path in paths:
        array = load_labeled(path)
        start = DEPTH_START
        if rng is not None:
            start += rng.randint(-depth_jitter, depth_jitter)
            if rng.random() < 0.5:
                array = array[:, :, ::-1]
            if rng.random() < 0.5:
                array = array[:, ::-1, :]
        rows.append(np.concatenate([array[start:start + 48], array[65:67]]))
    tensor = torch.from_numpy(np.stack(rows)).float()
    return tensor[:, :48], tensor[:, 48], tensor[:, 49]


def load_manifest(path):
    """Require explicit relative paths contained in the manifest directory."""
    path = Path(path).resolve(strict=True)
    content = json.loads(path.read_text(encoding="utf-8"))
    groups, seen = {}, set()
    for cohort in content["cohorts"]:
        name = cohort["id"]
        if not isinstance(name, str) or not name or name in groups:
            raise ValueError("Cohort IDs must be unique nonempty strings")
        paths = []
        for value in cohort["tiles"]:
            relative = Path(value)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".npy":
                raise ValueError("Tile paths must be relative .npy files under the manifest directory")
            tile = (path.parent / relative).resolve(strict=True)
            if not tile.is_relative_to(path.parent) or not tile.is_file() or tile in seen:
                raise ValueError("Tile path escapes the manifest directory or is duplicated")
            paths.append(tile)
            seen.add(tile)
        if not paths:
            raise ValueError("Every cohort must contain tiles")
        groups[name] = paths
    if not groups:
        raise ValueError("Manifest contains no cohorts")
    return groups


def fingerprint(groups, poll):
    """Bind ordered cohort membership and content to a training checkpoint."""
    digest = hashlib.sha256()
    for name, paths in groups.items():
        digest.update(json.dumps([name, len(paths)]).encode())
        for path in paths:
            poll()
            load_labeled(path)
            with path.open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def save_array(path, array):
    with Path(path).open("xb") as handle:
        np.save(handle, array, allow_pickle=False)
