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


if __name__ == "__main__":
    main()
