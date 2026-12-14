"""Storage for Ollie's local audio features."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .detection import PROFILE_SHAPE


def directory() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "ollie/profiles"


def validate_name(name: str) -> None:
    if not re.fullmatch(r"[\w -]{1,48}", name) or not name.strip():
        raise ValueError("Use 1–48 letters, numbers, spaces, hyphens or underscores.")


def validate(data: np.ndarray, name: str) -> None:
    if (
        data.shape != PROFILE_SHAPE
        or data.dtype.kind != "f"
        or not np.isfinite(data).all()
        or not np.allclose(np.linalg.norm(data, axis=1), 1.0)
    ):
        raise ValueError(f"Invalid profile for {name}. Record it again.")


def save(name: str, examples: np.ndarray) -> None:
    validate_name(name)
    validate(examples, name)
    folder = directory()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.save(stream, examples, allow_pickle=False)
            stream.close()
            temp.replace(folder / f"{name}.npy")
        finally:
            temp.unlink(missing_ok=True)


def load() -> dict[str, np.ndarray]:
    profiles = {}
    for path in sorted(directory().glob("*.npy")):
        validate_name(path.stem)
        data = np.load(path, allow_pickle=False)
        validate(data, path.stem)
        profiles[path.stem] = data
    return profiles
