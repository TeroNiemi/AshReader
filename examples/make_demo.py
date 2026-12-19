"""Generate synthetic fixtures for testing the command-line workflow."""
import argparse
import json
from pathlib import Path

import numpy as np

from ashreader.data import pack_tile, save_array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    rng = np.random.default_rng(42)
    cohorts = []
    for i in range(2):
        volume = rng.integers(0, 256, (65, 128, 128), dtype=np.uint8)
        labels = np.zeros((128, 128), dtype=np.uint8)
        labels[32:96, 48:80] = 1
        mask = np.ones_like(labels)
        tile = f"tile_{i}.npy"
        save_array(args.output / tile, pack_tile(volume, labels, mask))
        if i == 0:
            save_array(args.output / "volume.npy", volume)
            save_array(args.output / "labels.npy", labels)
            save_array(args.output / "mask.npy", mask)
        cohorts.append({"id": f"synthetic-{i}", "tiles": [tile]})
    with (args.output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"cohorts": cohorts}, handle, indent=2)

    # A wider synthetic surface exercises overlap, non-aligned edges and ROI.
    surface = rng.integers(0, 256, (65, 193, 259), dtype=np.uint8)
    save_array(args.output / "surface.npy", surface)
    zarr = args.output / "surface.zarr"
    zarr.mkdir(exist_ok=False)
    with (zarr / ".zarray").open("x", encoding="utf-8") as handle:
        json.dump({"zarr_format": 2, "shape": list(surface.shape), "chunks": [65, 128, 128],
                   "dtype": "|u1", "compressor": None, "fill_value": 0,
                   "order": "C", "filters": None, "dimension_separator": "."}, handle)
    for iy, y in enumerate(range(0, surface.shape[1], 128)):
        for ix, x in enumerate(range(0, surface.shape[2], 128)):
            patch = surface[:, y:y + 128, x:x + 128]
            chunk = np.zeros((65, 128, 128), dtype=np.uint8)
            chunk[:, :patch.shape[1], :patch.shape[2]] = patch
            with (zarr / f"0.{iy}.{ix}").open("xb") as handle:
                handle.write(chunk.tobytes())


if __name__ == "__main__":
    main()
