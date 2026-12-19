"""Command-line preprocessing, training, inference and evaluation."""
import argparse
import json
import signal
import time
from pathlib import Path

import torch

from .data import input_tensor, load_array, load_manifest, pack_tile, save_array
from .metrics import evaluate
from .training import load_model, sha256, train, training_lock, write_json
from .volume import open_volume
from .inference import predict_segment
from .benchmark import benchmark_cpu, select_tiles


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
    segment = commands.add_parser("predict-segment", help="Stream CPU inference over a local surface volume or ROI")
    for flag in ("volume", "checkpoint", "output"):
        segment.add_argument("--"+flag, type=Path, required=True)
    segment.add_argument("--roi", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"))
    segment.add_argument("--stride", type=int, default=64)
    segment.add_argument("--batch-size", type=int, default=8)
    segment.add_argument("--layout", choices=("contiguous", "channels_last"), default="channels_last")
    segment.add_argument("--threads", type=int, default=8)
    segment.add_argument("--cache-mib", type=int, default=128)
    segment.add_argument("--max-chunk-mib", type=int, default=64)
    segment.add_argument("--max-buffer-mib", type=int, default=256)
    segment.add_argument("--max-seconds", type=int)
    segment.add_argument("--stop-file", type=Path)
    bench = commands.add_parser("benchmark-cpu", help="Compare fixed CPU backends on explicitly listed labeled tiles")
    for flag in ("manifest", "checkpoint", "output"):
        bench.add_argument("--"+flag, type=Path, required=True)
    bench.add_argument("--tiles-per-cohort", type=int, default=32)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--seed", type=int, default=20271219)
    bench.add_argument("--threads", type=int, default=8)
    bench.add_argument("--ordered", action="store_true", help="Use all tiles in exact manifest order")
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
    elif args.command == "predict-segment":
        if not 1 <= args.threads <= 8 or args.cache_mib < 0 or args.max_chunk_mib <= 0 or args.max_buffer_mib <= 0:
            parser.error("Threads must be 1–8 and memory limits must be valid")
        if args.max_seconds is not None and args.max_seconds <= 0:
            parser.error("Maximum duration must be positive")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        deadline = time.monotonic() + args.max_seconds if args.max_seconds is not None else float("inf")
        stop = False

        def request_stop(*_):
            nonlocal stop
            stop = True

        def poll():
            if stop or time.monotonic() >= deadline or (args.stop_file and args.stop_file.exists()):
                raise InterruptedError("Stop requested; any partial output is preserved without a completion receipt")

        def progress(done, total):
            if done == total or done % 100 < args.batch_size:
                print(f"Windows: {done}/{total}", flush=True)

        signal.signal(signal.SIGINT, request_stop)
        poll()
        volume = open_volume(args.volume, cache_bytes=args.cache_mib * 1024**2,
                             max_chunk_bytes=args.max_chunk_mib * 1024**2)
        model = load_model(args.checkpoint)
        try:
            result = predict_segment(volume, model, args.output, roi=args.roi, stride=args.stride,
                                     batch_size=args.batch_size, layout=args.layout, max_buffer_bytes=args.max_buffer_mib * 1024**2,
                                     poll=poll, progress=progress,
                                     provenance={"checkpoint_sha256": sha256(args.checkpoint), "threads": args.threads,
                                                 "torch": str(torch.__version__), "input": args.volume.name})
        except InterruptedError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "benchmark-cpu":
        if not 1 <= args.threads <= 8:
            parser.error("Threads must be 1–8")
        if args.output.exists():
            raise FileExistsError("Benchmark output already exists")
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        groups = load_manifest(args.manifest)
        paths = [path for group in groups.values() for path in group] if args.ordered else select_tiles(groups, args.tiles_per_cohort, args.seed)
        result = benchmark_cpu(args.checkpoint, paths, repeats=args.repeats)
        result.update(seed=args.seed, ordered=args.ordered, checkpoint_sha256=sha256(args.checkpoint), torch=str(torch.__version__),
                      manifest_sha256=sha256(args.manifest))
        write_json(args.output, result)
        print(json.dumps(result, indent=2, allow_nan=False))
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
