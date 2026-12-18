"""Bounded reference training with immutable, verified checkpoints."""
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from . import __version__
from .data import fingerprint, sample_batch
from .model import InkReader


def objective(logits, labels, mask, dice_weight):
    bce = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * mask).sum() / mask.sum().clamp_min(1)
    prob = logits.sigmoid() * mask
    dice = 1 - (2 * (prob * labels).sum() + 1) / (prob.sum() + (labels * mask).sum() + 1)
    return bce + dice_weight * dice


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_checkpoint(path, state):
    with Path(path).open("xb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    write_json(Path(path).with_suffix(".receipt.json"), {"sha256": sha256(path), "step": state["step"]})


def load_checkpoint(path):
    path = Path(path)
    receipt = json.loads(path.with_suffix(".receipt.json").read_text(encoding="utf-8"))
    if sha256(path) != receipt["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] != receipt["step"]:
        raise ValueError("Checkpoint step mismatch")
    return state


def load_model(path):
    """Load a trusted compatible checkpoint; validate a receipt when present."""
    path = Path(path)
    state = load_checkpoint(path) if path.with_suffix(".receipt.json").exists() else torch.load(path, map_location="cpu", weights_only=True)
    model = InkReader()
    model.load_state_dict(state["weights"], strict=True)
    model.eval()
    return model


@contextmanager
def training_lock(directory):
    """Prevent concurrent CLI training attempts under the same output parent."""
    path = Path(directory) / ".ashreader-training.lock"
    try:
        with path.open("xb") as handle:
            handle.write(b"\0")
    except FileExistsError:
        pass
    with path.open("r+b") as handle:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def validate_config(config, groups):
    integers = ("steps", "tiles_per_cohort", "checkpoint_every", "max_seconds", "threads")
    if any(type(config[key]) is not int or config[key] < 1 for key in integers):
        raise ValueError("Steps, batch, checkpoint interval, duration and threads must be positive integers")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if type(config["depth_jitter"]) is not int or not 0 <= config["depth_jitter"] <= 8:
        raise ValueError("Depth jitter must be an integer from zero to eight")
    for key in ("lr", "weight_decay", "dice_weight", "clip"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"Invalid {key}")
    if config["lr"] <= 0 or config["clip"] <= 0 or any(len(paths) < config["tiles_per_cohort"] for paths in groups.values()):
        raise ValueError("Learning rate, gradient cap and cohort sample sizes must be valid")


def train(groups, config, output, resume=None, stop_requested=lambda: False):
    """Train from scratch or continue the exact same fixed configuration."""
    validate_config(config, groups)
    output = Path(output)
    output.mkdir(exist_ok=False)
    deadline = time.monotonic() + config["max_seconds"]

    def poll():
        if stop_requested() or (output / "stop_requested.txt").exists() or time.monotonic() >= deadline:
            raise InterruptedError("Stop request or attempt deadline")
        if shutil.disk_usage(output).free < 10 * 1024**3 + 128 * 1024**2:
            raise InterruptedError("Disk reserve reached")

    try:
        data_sha = fingerprint(groups, poll)
    except InterruptedError as exc:
        write_json(output / "result.json", {"status": "paused", "reason": str(exc), "step": 0})
        return
    torch.manual_seed(config["seed"])
    model = InkReader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    step = 0
    parent_sha = None
    if resume is not None:
        state = load_checkpoint(resume)
        if (state["version"], state["config"], state["data_sha"]) != (__version__, config, data_sha):
            raise ValueError("Checkpoint configuration, version or dataset mismatch")
        step = state["step"]
        if not 0 <= step < config["steps"]:
            raise ValueError("Checkpoint is outside the unfinished training budget")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        parent_sha = sha256(resume)
    write_json(output / "manifest.json", dict(version=__version__, config=config, data_sha=data_sha,
               parent_sha=parent_sha, torch=str(torch.__version__)))

    def checkpoint(kind):
        save_checkpoint(output / f"checkpoint_{step:09d}_{kind}.pt", dict(version=__version__, config=config,
            data_sha=data_sha, parent_sha=parent_sha, step=step, examples=step*config["tiles_per_cohort"]*len(groups),
            weights=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state()))

    try:
        while step < config["steps"]:
            poll()
            rng = random.Random(config["seed"] + step)
            paths = [path for group in groups.values() for path in rng.sample(group, config["tiles_per_cohort"])]
            x, y, m = sample_batch(paths, rng, config["depth_jitter"])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x), y, m, config["dice_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            with (output / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "loss": loss.item()}, allow_nan=False) + "\n")
            if step % config["checkpoint_every"] == 0:
                checkpoint("periodic")
        checkpoint("complete")
        write_json(output / "result.json", {"status": "complete", "step": step})
    except InterruptedError as exc:
        checkpoint("paused")
        write_json(output / "result.json", {"status": "paused", "step": step, "reason": str(exc)})
