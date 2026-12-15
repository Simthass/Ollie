"""Optional suppression of stationary noise in a 16 kHz mono analysis buffer."""

import numpy as np

FRAME = 512
HOP = FRAME // 2
# Periodic square-root Hann. Analysis and synthesis windows multiply to a
# Hann pair whose two halves sum to one at 50% overlap.
WINDOW = np.sqrt(np.hanning(FRAME + 1)[:-1]).astype(np.float32)


def denoise(samples: np.ndarray) -> np.ndarray:
    """Attenuate persistent energy without amplifying quiet input or retaining audio."""
    if samples.ndim != 1 or samples.dtype.kind != "f" or not np.isfinite(samples).all():
        raise ValueError("Expected finite mono floating-point audio.")
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size < FRAME * 4 or not audio.any():
        return audio.copy()

    padded = np.pad(audio, (HOP, HOP + (-len(audio)) % HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    spectrum = np.fft.rfft(frames * WINDOW)
    magnitude = np.abs(spectrum)
    # Estimate a separate floor for each frequency from interior frames.
    # Deep attenuation is reserved for stable bins, e.g. a fan's tonal hum.
    floor, upper = np.quantile(magnitude[1:-1], (0.25, 0.75), axis=0)
    steady = upper <= 1.25 * floor
    ratio = floor / np.maximum(magnitude, 1e-10)
    gain = np.where(
        steady,
        np.clip(1 - 1.8 * ratio, 0.02, 1.0),
        np.clip(1 - 0.6 * ratio, 0.55, 1.0),
    )
    filtered = np.fft.irfft(spectrum * gain, n=FRAME) * WINDOW
    # Reconstruct only complete overlapping halves, discarding the padded edges.
    result = (filtered[:-1, HOP:] + filtered[1:, :HOP]).reshape(-1)
    return np.clip(result[: len(audio)], -1, 1).astype(np.float32)
