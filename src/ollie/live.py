"""Offline, continuous YAMNet inference for the default microphone."""

import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import rules
from .audio import desktop_alert, microphone
from .filtering import AlertFilter
from .noise import denoise
from .preprocessing import MicrophoneReader
from .yamnet import Yamnet

# 96 spectrogram frames with 160-sample spacing and a 400-sample analysis window.
# Use a single complete YAMNet patch so no padded frame biases a live score.
PATCH = 95 * 160 + 400
# Half the offline patch stride gives brief sounds another chance at confirmation.
STRIDE = 24 * 160


def windows(
    stream: MicrophoneReader, on_gap: Callable[[], None] | None = None
) -> Iterator[np.ndarray]:
    """Yield complete, overlapping windows. Never join audio across a gap."""
    tail = np.empty(0, dtype=np.float32)
    while True:
        chunk, overflow = stream.read(PATCH - len(tail))
        if overflow:
            if on_gap is not None:
                on_gap()
            tail = np.empty(0, dtype=np.float32)
            continue
        patch = np.concatenate((tail, chunk[:, 0]))
        tail = patch[STRIDE:]
        yield patch


def listen_ai(
    threshold: float | None,
    watch: Sequence[str],
    show_scores: bool,
    mode: str | None = None,
    *,
    reduce_noise: bool = False,
    max_alerts: int = 3,
) -> None:
    engine = Yamnet()
    settings = rules.resolve(engine.labels, watch, threshold, mode)
    print("YAMNet watching", ", ".join(engine.labels[i] for i in settings), flush=True)
    alerts = AlertFilter(settings)
    # A slow notification daemon must not stall capture or grow an unbounded queue.
    pending = deque()
    with ThreadPoolExecutor(max_workers=1) as worker, microphone() as stream:
        for patch in windows(stream, alerts.reset_evidence):
            scores, _ = engine.infer(denoise(patch) if reduce_noise else patch)
            frame = scores[0]
            if show_scores:
                top = np.argsort(-frame)[:3]
                print(" | ".join(f"{engine.labels[i]} {frame[i]:.3f}" for i in top), flush=True)
            events = alerts.process_many(frame, time.monotonic(), limit=max_alerts)
            if not events:
                continue
            desktop = []
            for index, peak in events:
                name = engine.labels[index]
                print(f"Detected {name} • YAMNet score {peak:.3f}", flush=True)
                if settings[index].desktop:
                    desktop.append(name)
            while pending and pending[0].done():
                pending.popleft().result()
            if desktop and len(pending) < 3:
                pending.append(worker.submit(desktop_alert, " · ".join(desktop)))
