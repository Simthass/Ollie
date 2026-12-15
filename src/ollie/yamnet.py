"""Local CPU inference for the pinned waveform-input YAMNet export."""

import csv
import io

import numpy as np

from . import models
from .preprocessing import MAX_SAMPLES
from .preprocessing import read_clip as read_clip

CLASSES = 521
EMBEDDING_SIZE = 1024
# 96 spectrogram frames with 160-sample spacing and a 400-sample analysis window.
# Use a single complete YAMNet patch so no padded frame biases a live score.
PATCH = 95 * 160 + 400
# Half the offline patch stride gives brief sounds another chance at confirmation.
STRIDE = 24 * 160


def _labels(data: bytes) -> tuple[str, ...]:
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if len(rows) != CLASSES or any(
        row.get("index") != str(i) or not row.get("display_name") for i, row in enumerate(rows)
    ):
        raise ValueError("Invalid YAMNet class map.")
    return tuple(row["display_name"] for row in rows)


def load_labels() -> tuple[str, ...]:
    """Read the verified class map without starting the inference runtime."""
    return _labels(models.read(models.LABELS))


class Yamnet:
    """Reuse one runtime session across multiple clips."""

    def __init__(self) -> None:
        graph = models.read(models.GRAPH)
        self.labels = load_labels()
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "ONNX Runtime is unavailable. Run python -m pip install -e '.[ai]' "
                "from the Ollie repository."
            ) from exc

        try:
            ort.disable_telemetry_events()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            # The listener waits 240 ms between windows. Let the worker sleep while idle.
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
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
