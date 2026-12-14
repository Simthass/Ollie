"""Nearest-example matching of short sounds without storing raw audio."""

import numpy as np

from .preprocessing import RATE as RATE

WINDOW = RATE * 2
HOP = RATE // 5
SAMPLES = 3
BANDS = 60
SLICES = ((0, 8), (8, 25), (25, 55), (55, 100))
PROFILE_SHAPE = (SAMPLES, BANDS * len(SLICES))


def features(samples: np.ndarray) -> np.ndarray | None:
    """Align a two-second mono clip to its first strong frame and pool frequency bands."""
    if samples.shape != (WINDOW,) or not np.isfinite(samples).all():
        raise ValueError("Expected two seconds of finite mono audio at 16 kHz.")
    frames = np.lib.stride_tricks.sliding_window_view(samples, 512)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(frames**2, axis=1))
    peak = energy.max()
    if peak < 0.003:
        return None

    onset = int(np.argmax(energy >= 0.35 * peak))
    active = frames[onset : onset + 100]
    spectrum = abs(np.fft.rfft(active * np.hanning(512)))[:, 4:244]
    bands = np.zeros((100, BANDS))
    bands[: len(active)] = np.linalg.norm(spectrum.reshape(-1, BANDS, 4), axis=2)
    vector = np.concatenate([bands[start:end].mean(axis=0) for start, end in SLICES])
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-10 else None


def match(
    samples: np.ndarray, profiles: dict[str, np.ndarray], threshold: float
) -> tuple[str, float] | None:
    """Require two of the three example similarities to meet the cutoff."""
    vector = features(samples)
    if vector is None or not profiles:
        return None
    score, name = max(
        (float(np.median(examples @ vector)), name) for name, examples in profiles.items()
    )
    return (name, score) if score >= threshold else None
