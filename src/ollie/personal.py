"""Local few-shot sound matching using the YAMNet embedding output."""

from collections.abc import Iterator

import numpy as np

from . import profiles
from .yamnet import PATCH, STRIDE, Yamnet

SIMILARITY = 0.80
MIN_LEVEL = 0.003
MIN_AGREEMENT = 0.50


def patches(samples: np.ndarray) -> Iterator[np.ndarray]:
    """Match live spacing and include the end of the recording."""
    if len(samples) < PATCH:
        yield np.pad(samples, (0, PATCH - len(samples)))
        return
    last = len(samples) - PATCH
    for start in range(0, last, STRIDE):
        yield samples[start : start + PATCH]
    yield samples[last:]


def example(engine: Yamnet, samples: np.ndarray) -> np.ndarray | None:
    """Embed just the strongest window, ignoring constant offsets and quiet input."""
    patch = max(patches(samples), key=np.std)
    if np.std(patch) < MIN_LEVEL:
        return None
    _, embeddings = engine.infer(patch)
    norm = np.linalg.norm(embeddings[0])
    return embeddings[0] / norm if norm > 0 else None


def save(name: str, examples: np.ndarray) -> None:
    # Each example must resemble at least one other recording.
    agreement = examples @ examples.T
    np.fill_diagonal(agreement, 0)
    if np.any(agreement.max(axis=1) < MIN_AGREEMENT):
        raise ValueError("Recordings sound too different. Try again in a quiet room.")
    profiles.save(name, examples, personal=True)


class Matcher:
    def __init__(self) -> None:
        known = profiles.load(personal=True)
        if not known:
            raise ValueError('No personal profiles. Run ollie learn "Front door" --personal.')
        self.names = tuple(known)
        self.examples = np.stack(list(known.values()))

    def scores(self, patch: np.ndarray, embedding: np.ndarray) -> np.ndarray:
        """Median cosine similarity requires agreement from two of three examples."""
        norm = np.linalg.norm(embedding)
        if norm == 0 or np.std(patch) < MIN_LEVEL:
            return np.zeros(len(self.names), dtype=np.float32)
        similarities = self.examples @ (embedding / norm)
        return np.clip(np.median(similarities, axis=1), 0, 1)

    def classify(
        self, engine: Yamnet, samples: np.ndarray, top: int
    ) -> list[tuple[str, float]]:
        peaks = np.zeros(len(self.names), dtype=np.float32)
        for patch in patches(samples):
            _, embeddings = engine.infer(patch)
            np.maximum(peaks, self.scores(patch, embeddings[0]), out=peaks)
        return [(self.names[i], float(peaks[i])) for i in np.argsort(-peaks)[:top]]
