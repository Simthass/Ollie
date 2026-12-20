"""In-memory personal sound training for desktop and other local clients."""

import hashlib
from pathlib import Path

import numpy as np

from . import personal, profiles
from .audio import microphone
from .detection import HOP, SAMPLES, WINDOW
from .preprocessing import read_clip
from .yamnet import Yamnet


class Training:
    def __init__(self):
        self.engine = None
        self.examples = []
        self.digests = set()

    @property
    def count(self):
        return len(self.examples)

    def add(self, samples: np.ndarray) -> int:
        if self.count >= SAMPLES:
            raise ValueError("All samples are collected. Save or reset.")
        digest = hashlib.sha256(samples).digest()
        if digest in self.digests:
            raise ValueError("Use a different recording for each example.")
        if self.engine is None:
            self.engine = Yamnet()
        vector = personal.example(self.engine, samples)
        if vector is None:
            raise ValueError("Recording too quiet. Try again.")
        self.examples.append(vector)
        self.digests.add(digest)
        return self.count

    def from_file(self, path: Path) -> int:
        return self.add(read_clip(path))

    def record(self) -> int:
        if self.count >= SAMPLES:
            raise ValueError("All samples are collected.")
        with microphone(announce=False) as stream:
            _, warmup_gap = stream.read(HOP)
            data, gap = stream.read(WINDOW)
        if warmup_gap or gap:
            raise RuntimeError("Audio dropped; record again.")
        return self.add(data[:, 0])

    def save(self, name: str, *, replace: bool = False) -> None:
        profiles.validate_name(name)
        if self.count != SAMPLES:
            raise ValueError(f"Collect {SAMPLES} examples before saving.")
        if not replace and name in profiles.load(personal=True):
            raise ValueError(
                "Profile already exists. Choose another name or allow replacement."
            )
        personal.save(name, np.stack(self.examples))
