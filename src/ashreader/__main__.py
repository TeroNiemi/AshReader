"""Command-line preprocessing, training, inference and evaluation."""
import argparse
import json
import signal
from pathlib import Path

import torch

from .data import input_tensor, load_array, load_manifest, pack_tile, save_array
from .metrics import evaluate
from .training import load_model, train, training_lock, write_json


def main():
    parser = argparse.ArgumentParser(description="AshReader CT ink localization")
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="Pack an aligned volume, label and mask")
    for flag in ("volume", "labels", "mask", "output"):
        pack.add_argument("--"+flag, type=Path, required=True)
    fit = commands.add_parser("train", help="Train or resume a fixed reference recipe")
    for flag in ("manifest", "config", "output"):
        fit.add_argument("--"+flag, type=Path, required=True)
    fit.add_argument("--resume", type=Path)
    pred = commands.add_parser("predict", help="Predict a 128×128 ink-probability map")
    for flag in ("volume", "checkpoint", "output"):
        pred.add_argument("--"+flag, type=Path, required=True)
    score = commands.add_parser("evaluate", help="Evaluate explicit labeled cohorts")
    for flag in ("manifest", "checkpoint", "output"):
        score.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        save_array(args.output, pack_tile(load_array(args.volume), load_array(args.labels), load_array(args.mask)))
    elif args.command == "train":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        torch.set_num_threads(config["threads"])
        torch.set_num_interop_threads(1)
        stop = False

        def request_stop(*_):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, request_stop)
        with training_lock(args.output.parent):
            train(load_manifest(args.manifest), config, args.output, args.resume, lambda: stop)
    else:
        torch.set_num_threads(8)
        torch.set_num_interop_threads(1)
        model = load_model(args.checkpoint)
        if args.command == "predict":
            with torch.no_grad():
                prediction = model(input_tensor(load_array(args.volume))[None]).sigmoid().numpy()[0]
            save_array(args.output, prediction)
        else:
            paths = [path for group in load_manifest(args.manifest).values() for path in group]
            write_json(args.output, evaluate(model, paths))


if __name__ == "__main__":
    main()
