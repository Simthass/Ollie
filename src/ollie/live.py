"""Offline, continuous YAMNet inference for the default microphone."""

import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from difflib import get_close_matches

import numpy as np

from .audio import desktop_alert, microphone
from .preprocessing import MicrophoneReader
from .yamnet import Yamnet

# 96 spectrogram frames with 160-sample spacing and a 400-sample analysis window.
# Use a single complete YAMNet patch so no padded frame biases a live score.
PATCH = 95 * 160 + 400
STRIDE = 48 * 160
DEFAULT_WATCH = ("Doorbell", "Ding-dong", "Knock")
AI_THRESHOLD = 0.35
COOLDOWN = 6.0


def windows(stream: MicrophoneReader) -> Iterator[np.ndarray]:
    """Yield complete, overlapping windows. Never join audio across a gap."""
    tail = np.empty(0, dtype=np.float32)
    while True:
        chunk, overflow = stream.read(PATCH - len(tail))
        if overflow:
            tail = np.empty(0, dtype=np.float32)
            continue
        patch = np.concatenate((tail, chunk[:, 0]))
        tail = patch[STRIDE:]
        yield patch


def watch_indices(labels: Sequence[str], watch: Sequence[str]) -> list[int]:
    indices = {label.casefold(): i for i, label in enumerate(labels)}
    selected = []
    for name in watch:
        key = name.strip().casefold()
        if key not in indices:
            matches = get_close_matches(key, indices, n=1)
            hint = f" Did you mean {labels[indices[matches[0]]]}?" if matches else ""
            raise ValueError(f"Unknown YAMNet label {name!r}.{hint}")
        if indices[key] not in selected:
            selected.append(indices[key])
    return selected


def listen_ai(threshold: float, watch: Sequence[str], show_scores: bool) -> None:
    engine = Yamnet()
    indices = watch_indices(engine.labels, watch or DEFAULT_WATCH)
    print("YAMNet watching", ", ".join(engine.labels[i] for i in indices), flush=True)
    cooldown = {}
    # A slow notification daemon must not stall capture or grow an unbounded queue.
    pending = deque()
    with ThreadPoolExecutor(max_workers=1) as worker, microphone() as stream:
        for patch in windows(stream):
            scores, _ = engine.infer(patch)
            frame = scores[0]
            if show_scores:
                top = np.argsort(-frame)[:3]
                print(" | ".join(f"{engine.labels[i]} {frame[i]:.3f}" for i in top), flush=True)
            now = time.monotonic()
            eligible = [
                i for i in indices if frame[i] >= threshold and now >= cooldown.get(i, 0)
            ]
            if not eligible:
                continue
            winner = max(eligible, key=frame.__getitem__)
            name = engine.labels[winner]
            cooldown[winner] = now + COOLDOWN
            print(f"Detected {name} • YAMNet score {frame[winner]:.3f}", flush=True)
            while pending and pending[0].done():
                pending.popleft().result()
            if len(pending) < 3:
                pending.append(worker.submit(desktop_alert, name))
