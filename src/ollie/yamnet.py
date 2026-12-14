"""Local CPU inference for the pinned waveform-input YAMNet export."""

import csv
import io
import wave
from pathlib import Path

import numpy as np

from . import models
from .detection import RATE

CLASSES = 521
EMBEDDING_SIZE = 1024
MAX_SAMPLES = 30 * RATE


def read_clip(path: Path) -> np.ndarray:
    """Accept only native-rate PCM clips until resampling is supported."""
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError("Expected a mono 16 kHz, 16-bit PCM WAV.")
            frames = wav.getnframes()
            if not 0 < frames <= MAX_SAMPLES:
                raise ValueError("Use a nonempty clip up to 30 seconds long.")
            raw = wav.readframes(frames)
            if len(raw) != 2 * frames:
                raise ValueError("Truncated WAV file.")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Expected a valid PCM WAV file.") from exc
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)


def _labels(data: bytes) -> tuple[str, ...]:
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if len(rows) != CLASSES or any(
        row.get("index") != str(i) or not row.get("display_name") for i, row in enumerate(rows)
    ):
        raise ValueError("Invalid YAMNet class map.")
    return tuple(row["display_name"] for row in rows)


class Yamnet:
    """Reuse one runtime session across multiple clips."""

    def __init__(self) -> None:
        graph = models.read(models.GRAPH)
        self.labels = _labels(models.read(models.LABELS))
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "ONNX Runtime is unavailable. Run python -m pip install -e '.[ai]' "
                "from the Ollie repository."
            ) from exc

        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(
                graph, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise RuntimeError(f"ONNX Runtime could not load YAMNet. {exc}") from exc

    def infer(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return frame-level class scores and embeddings for 16 kHz mono audio."""
        if (
            waveform.ndim != 1
            or not 0 < waveform.size <= MAX_SAMPLES
            or waveform.dtype.kind != "f"
            or not np.isfinite(waveform).all()
            or np.max(np.abs(waveform)) > 1
        ):
            raise ValueError("Expected 0–30 s of nonempty mono float audio in [-1, 1].")
        samples = np.ascontiguousarray(waveform, dtype=np.float32)
        try:
            scores, embeddings = self.session.run(
                ["output_0", "output_1"], {"waveform": samples}
            )
        except Exception as exc:
            raise RuntimeError(f"YAMNet inference failed. {exc}") from exc
        if (
            scores.ndim != 2
            or scores.shape[1] != CLASSES
            or scores.shape[0] == 0
            or embeddings.shape != (scores.shape[0], EMBEDDING_SIZE)
            or not np.isfinite(scores).all()
            or not np.isfinite(embeddings).all()
        ):
            raise RuntimeError("Unexpected YAMNet output.")
        return scores, embeddings

    def classify(self, samples: np.ndarray, top: int = 5) -> list[tuple[str, float]]:
        scores, _ = self.infer(samples)
        mean = scores.mean(axis=0)
        return [(self.labels[i], float(mean[i])) for i in np.argsort(-mean)[:top]]
