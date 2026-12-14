"""Pinned YAMNet assets. Only an explicit install may access the network."""

import hashlib
import os
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd"
BASE_URL = f"https://huggingface.co/audiomagic/yamnet-onnx/resolve/{REVISION}"
GRAPH = "yamnet.onnx"
LABELS = "yamnet_class_map.csv"
ASSETS = {
    GRAPH: (16093355, "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e"),
    LABELS: (14096, "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"),
}


def directory() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "ollie" / "models" / "yamnet" / REVISION


def _check(name: str, data: bytes) -> bytes:
    size, digest = ASSETS[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Integrity check failed for {name}. Run ollie model install.")
    return data


def read(name: str) -> bytes:
    """Verify the exact bytes passed to the runtime, including on offline loads."""
    size, _ = ASSETS[name]
    try:
        with (directory() / name).open("rb") as stream:
            return _check(name, stream.read(size + 1))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing {name}. Run ollie model install.") from exc


def status() -> str:
    if not any((directory() / name).exists() for name in ASSETS):
        return "missing"
    try:
        for name in ASSETS:
            read(name)
    except ValueError:
        return "incomplete or corrupt"
    return "verified"


def install() -> None:
    folder = directory()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        pending = []
        for name, (size, _) in ASSETS.items():
            try:
                read(name)
                continue
            except ValueError:
                pass
            print(f"Downloading {name}…", flush=True)
            try:
                with urlopen(f"{BASE_URL}/{name}", timeout=90) as response:
                    data = response.read(size + 1)
            except (OSError, HTTPException) as exc:
                raise RuntimeError(
                    f"Could not download {name}. Retry ollie model install. {exc}"
                ) from exc
            temp = Path(staging) / name
            temp.write_bytes(_check(name, data))
            pending.append(temp)
        # Publish only after every download passes its checksum.
        for temp in pending:
            temp.replace(folder / temp.name)


def remove() -> None:
    for name in ASSETS:
        (directory() / name).unlink(missing_ok=True)
