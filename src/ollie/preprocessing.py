"""Prepare WAV files and microphone samples for Ollie's 16 kHz mono pipeline."""

import wave
from pathlib import Path

import numpy as np
import soxr

RATE = 16_000
MAX_SECONDS = 30
MAX_SAMPLES = RATE * MAX_SECONDS


def validate_format(rate: int, channels: int) -> None:
    if not 8_000 <= rate <= 192_000:
        raise ValueError("Expected an audio sample rate between 8 and 192 kHz.")
    if channels not in (1, 2):
        raise ValueError("Expected mono or stereo audio.")


def _decode(raw: bytes, width: int) -> np.ndarray:
    """Scale integer PCM by full scale, preserving relative sound levels."""
    if width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    if width == 3:
        # Shift the three little-endian bytes into signed int32's high bits.
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        samples = np.zeros(len(packed), dtype="<i4")
        samples.view(np.uint8).reshape(-1, 4)[:, 1:] = packed
        return samples.astype(np.float32) / np.float32(2**31)
    return np.frombuffer(raw, dtype=f"<i{width}").astype(np.float32) / np.float32(
        2 ** (width * 8 - 1)
    )


def _mono(frames: np.ndarray) -> np.ndarray:
    if not np.isfinite(frames).all():
        raise ValueError("Audio contains non-finite samples.")
    return frames[:, 0] if frames.shape[1] == 1 else frames.mean(axis=1)


def _bounded(samples: np.ndarray) -> np.ndarray:
    # Resampling can overshoot even when source samples were in range.
    return np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)


def read_clip(path: Path) -> np.ndarray:
    """Read a bounded integer PCM WAV and return one normalized float32 channel."""
    try:
        with wave.open(str(path), "rb") as wav:
            rate, channels = wav.getframerate(), wav.getnchannels()
            validate_format(rate, channels)
            width = wav.getsampwidth()
            count = wav.getnframes()
            if not 0 < count <= rate * MAX_SECONDS:
                raise ValueError(f"Use a nonempty clip up to {MAX_SECONDS} seconds long.")
            raw = wav.readframes(count)
            if len(raw) != count * channels * width:
                raise ValueError("Truncated WAV file.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a valid integer PCM WAV file.") from exc
    audio = _mono(_decode(raw, width).reshape(-1, channels))
    if rate != RATE:
        audio = soxr.resample(audio, rate, RATE, quality="HQ")
        if not audio.size:
            raise ValueError("Clip is too short to resample.")
    return _bounded(audio)


class MicrophoneReader:
    """Supply exact 16 kHz block sizes across stateful filter and device boundaries."""

    def __init__(self, stream, rate: int, channels: int):
        validate_format(rate, channels)
        self.stream = stream
        self.rate = rate
        self.converter = (
            soxr.ResampleStream(rate, RATE, 1, dtype="float32", quality="HQ")
            if rate != RATE
            else None
        )
        self.pending = np.empty(0, dtype=np.float32)

    def read(self, count: int) -> tuple[np.ndarray, bool]:
        if self.converter is None:
            raw, dropped = self.stream.read(count)
            return _bounded(_mono(raw))[:, None], dropped

        # Read short native blocks. The resampler buffers samples internally and
        # may return a different number of output frames on each call.
        chunks = [self.pending]
        available = len(self.pending)
        overflows = 0
        while available < count:
            raw, dropped = self.stream.read(self.rate // 25)
            if dropped:
                self.converter.clear()
                chunks.clear()
                available = 0
                overflows += 1
                if overflows >= 3:
                    raise RuntimeError("Repeated microphone overflows. Check the input device.")
            block = self.converter.resample_chunk(_mono(raw))
            chunks.append(block)
            available += len(block)
        samples = np.concatenate(chunks)
        self.pending = samples[count:].copy()
        return _bounded(samples[:count])[:, None], bool(overflows)
