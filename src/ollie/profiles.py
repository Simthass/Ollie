"""Storage for Ollie's local audio features."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import models
from .detection import PROFILE_SHAPE, SAMPLES
from .yamnet import EMBEDDING_SIZE


def directory() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "ollie/profiles"


def validate_name(name: str) -> None:
    if not re.fullmatch(r"[\w -]{1,48}", name) or not name.strip():
        raise ValueError("Use 1–48 letters, numbers, spaces, hyphens or underscores.")


def _folder(personal: bool) -> Path:
    # Embeddings from different model revisions may use different coordinates.
    return directory() / f"yamnet-{models.REVISION}" if personal else directory()


def forget(name: str, *, personal: bool) -> None:
    validate_name(name)
    try:
        (_folder(personal) / f"{name}.npy").unlink()
    except FileNotFoundError as exc:
        raise ValueError(f"No such profile: {name}.") from exc


def validate(data: np.ndarray, name: str, *, personal: bool = False) -> None:
    shape = (SAMPLES, EMBEDDING_SIZE) if personal else PROFILE_SHAPE
    if (
        not isinstance(data, np.ndarray)
        or data.shape != shape
        or data.dtype.kind != "f"
        or not np.isfinite(data).all()
        or not np.allclose(np.linalg.norm(data, axis=1), 1.0)
    ):
        raise ValueError(f"Invalid profile for {name}. Record it again.")


def save(
    name: str, examples: np.ndarray, *, personal: bool = False, replace: bool = True
) -> None:
    validate_name(name)
    validate(examples, name, personal=personal)
    folder = _folder(personal)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.save(stream, examples, allow_pickle=False)
            stream.close()
            target = folder / f"{name}.npy"
            if replace:
                temp.replace(target)
            else:
                try:
                    os.link(temp, target)
                except FileExistsError as exc:
                    raise ValueError(f"Profile {name!r} already exists.") from exc
        finally:
            temp.unlink(missing_ok=True)


def load(*, personal: bool = False) -> dict[str, np.ndarray]:
    profiles = {}
    for path in sorted(_folder(personal).glob("*.npy")):
        validate_name(path.stem)
        try:
            data = np.load(path, allow_pickle=False)
        except (ValueError, EOFError) as exc:
            raise ValueError(f"Invalid profile for {path.stem}. Record it again.") from exc
        validate(data, path.stem, personal=personal)
        profiles[path.stem] = data
    return profiles
