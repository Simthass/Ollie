"""Live input metering without recognition, storage or desktop notifications."""

import json
import math
import shutil
import sys
import time
from dataclasses import dataclass

import numpy as np

from . import devices
from .audio import microphone
from .preprocessing import RATE

BLOCK = RATE // 5
NEAR_CLIP = 0.99


def dbfs(amplitude: float) -> float | None:
    """Represent digital silence as null in JSON rather than nonstandard -Infinity."""
    return 20 * math.log10(amplitude) if amplitude > 0 else None


@dataclass
class Meter:
    blocks: int = 0
    dropped_blocks: int = 0
    samples: int = 0
    energy: float = 0.0
    peak: float = 0.0
    near_clip_samples: int = 0
    read_ms: float = 0.0
    max_read_ms: float = 0.0

    def observe(self, block: np.ndarray, dropped: bool, read_ms: float) -> dict:
        self.blocks += 1
        self.read_ms += read_ms
        self.max_read_ms = max(self.max_read_ms, read_ms)
        row = {
            "type": "block",
            "block": self.blocks,
            "dropped": bool(dropped),
            "read_ms": read_ms,
        }
        if dropped:
            self.dropped_blocks += 1
            return {
                **row,
                "rms_dbfs": None,
                "peak_dbfs": None,
                "near_clip_fraction": None,
                "status": "dropped",
            }
        data = np.asarray(block, dtype=np.float64)
        if data.size == 0 or not np.isfinite(data).all() or np.max(np.abs(data)) > 1:
            raise ValueError("Expected finite, normalized microphone samples.")
        energy = float(np.sum(data**2))
        peak = float(np.max(np.abs(data)))
        rms = math.sqrt(energy / data.size)
        near_clip = int(np.count_nonzero(np.abs(data) >= NEAR_CLIP))
        self.samples += data.size
        self.energy += energy
        self.peak = max(self.peak, peak)
        self.near_clip_samples += near_clip
        status = "near clipping" if near_clip else "quiet" if peak < 0.001 else "signal"
        return {
            **row,
            "rms_dbfs": dbfs(rms),
            "peak_dbfs": dbfs(peak),
            "near_clip_fraction": near_clip / data.size,
            "status": status,
        }

    def summary(self, *, interrupted: bool) -> dict:
        return {
            "type": "summary",
            "interrupted": interrupted,
            "blocks": self.blocks,
            "dropped_blocks": self.dropped_blocks,
            "valid_audio_seconds": self.samples / RATE,
            "rms_dbfs": dbfs(math.sqrt(self.energy / self.samples)) if self.samples else None,
            "peak_dbfs": dbfs(self.peak),
            "near_clip_fraction": self.near_clip_samples / self.samples
            if self.samples
            else None,
            "mean_read_ms": self.read_ms / self.blocks if self.blocks else None,
            "max_read_ms": self.max_read_ms if self.blocks else None,
        }


def _level(value: float | None) -> str:
    return f"{value:6.1f} dBFS" if value is not None else " silence   "


def _bar(value: float | None) -> str:
    filled = 0 if value is None else round(16 * max(0.0, min(1.0, (value + 60) / 60)))
    return "|" + "#" * filled + "-" * (16 - filled) + "|"


def run(device: devices.Selector, seconds: int | None, *, json_lines: bool) -> int:
    if seconds is not None and not 1 <= seconds <= 3600:
        raise ValueError("Choose a duration between 1 and 3600 seconds.")
    meter = Meter()
    interactive = sys.stdout.isatty() and not json_lines
    interrupted = False
    try:
        with microphone(device, announce=not json_lines) as stream:
            while seconds is None or meter.blocks < seconds * 5:
                start = time.perf_counter()
                block, dropped = stream.read(BLOCK)
                read_ms = (time.perf_counter() - start) * 1000
                row = meter.observe(block, dropped, read_ms)
                if json_lines:
                    print(json.dumps(row, allow_nan=False), flush=True)
                else:
                    line = (
                        f"{_bar(row['rms_dbfs'])} RMS {_level(row['rms_dbfs']).strip()}"
                        f"  Peak {_level(row['peak_dbfs']).strip()}  {row['status']}"
                        f"  Drops {meter.dropped_blocks}"
                    )
                    if interactive:
                        width = max(1, shutil.get_terminal_size().columns - 1)
                        print("\r\x1b[2K" + line[:width], end="", flush=True)
                    else:
                        print(line, flush=True)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if interactive:
            print()
    result = meter.summary(interrupted=interrupted)
    if json_lines:
        print(json.dumps(result, allow_nan=False), flush=True)
    else:
        print(
            f"{result['valid_audio_seconds']:.1f} s usable audio • "
            f"{meter.dropped_blocks}/{meter.blocks} dropped blocks • "
            f"RMS {_level(result['rms_dbfs'])} • peak {_level(result['peak_dbfs'])}"
        )
        if meter.samples:
            print(f"Near clipping {result['near_clip_fraction']:.2%} of valid samples")
        if meter.blocks:
            print(
                f"Read time mean {result['mean_read_ms']:.1f} ms • "
                f"max {result['max_read_ms']:.1f} ms"
            )
    return 130 if interrupted else 0 if meter.samples else 1
