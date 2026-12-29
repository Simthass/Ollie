"""Offline, continuous YAMNet inference for the default microphone."""

import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import devices, history, personal, rules, runtime
from .audio import desktop_alert, microphone
from .filtering import AlertFilter
from .noise import AdaptiveNoise, denoise
from .preprocessing import MicrophoneReader
from .yamnet import PATCH, STRIDE, Yamnet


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


def score_window(
    engine: Yamnet,
    patch: np.ndarray,
    *,
    use_builtin: bool,
    matcher: personal.Matcher | None,
    reduce_noise: bool,
) -> np.ndarray:
    """Share preprocessing and both model outputs between listening and replay."""
    audio = denoise(patch) if reduce_noise else patch
    scores, embeddings = engine.infer(audio)
    if matcher is None:
        return scores[0]
    similarities = matcher.scores(audio, embeddings[0])
    return np.concatenate((scores[0], similarities)) if use_builtin else similarities


def listen_ai(
    threshold: float | None,
    watch: Sequence[str],
    show_scores: bool,
    mode: str | None = None,
    *,
    reduce_noise: bool = False,
    adaptive_noise: bool = False,
    max_alerts: int = 3,
    use_builtin: bool = True,
    similarity: float | None = None,
    device: devices.Selector = None,
) -> None:
    if adaptive_noise and reduce_noise:
        raise ValueError("Choose only one noise reduction mode.")
    adaptive = AdaptiveNoise() if adaptive_noise else None
    matcher = personal.Matcher() if similarity is not None else None
    engine = Yamnet()
    labels = tuple(engine.labels) if use_builtin else ()
    offset = len(labels)
    settings = {}
    if use_builtin:
        settings = rules.resolve(labels, watch, threshold, mode)
    if matcher is not None:
        labels += tuple(f"Personal · {name}" for name in matcher.names)
        rule = rules.Rule(threshold=similarity, mode=mode or "balanced")
        settings.update(dict.fromkeys(range(offset, len(labels)), rule))
    print("YAMNet watching", ", ".join(labels[i] for i in settings), flush=True)
    alerts = AlertFilter(settings)
    # A slow notification daemon must not stall capture or grow an unbounded queue.
    pending = deque()
    capture = microphone() if device is None else microphone(device)
    source = (
        "combined"
        if use_builtin and matcher is not None
        else ("ai" if use_builtin else "personal")
    )
    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        capture as stream,
        runtime.session(source) as heartbeat,
    ):

        def on_gap():
            alerts.reset_evidence()
            if adaptive is not None:
                adaptive.reset()
            heartbeat.tick(gap=True)

        for patch in windows(stream, on_gap):
            if adaptive is not None:
                patch = adaptive.process(patch)
            frame = score_window(
                engine,
                patch,
                use_builtin=use_builtin,
                matcher=matcher,
                reduce_noise=reduce_noise,
            )
            heartbeat.tick()
            if show_scores:
                top = list(np.argsort(-frame[:offset])[:3])
                top.extend(offset + np.argsort(-frame[offset:])[:3])
                print(" | ".join(f"{labels[i]} {frame[i]:.3f}" for i in top), flush=True)
            events = alerts.process_many(frame, time.monotonic(), limit=max_alerts)
            if not events:
                continue
            desktop = []
            confirmed = []
            for index, peak in events:
                name = labels[index]
                metric = "YAMNet score" if index < offset else "similarity"
                print(f"Detected {name} • {metric} {peak:.3f}", flush=True)
                source = "ai" if index < offset else "personal"
                sound = name if source == "ai" else matcher.names[index - offset]
                confirmed.append(history.Event(sound, source, peak))
                if settings[index].desktop:
                    desktop.append(name)
            desktop_enabled = history.observe(confirmed)
            while pending and pending[0].done():
                pending.popleft().result()
            if desktop_enabled and desktop and len(pending) < 3:
                pending.append(worker.submit(desktop_alert, " · ".join(desktop)))
