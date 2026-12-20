"""Temporary alert suppression, shared by all local Ollie processes."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_MINUTES = 1440


def path() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return base / "ollie" / "snooze.json"


def deadline() -> float | None:
    file = path()
    if file.is_symlink():
        raise ValueError("Refusing linked snooze settings.")
    try:
        data = json.loads(file.read_bytes())
    except FileNotFoundError:
        return None
    if (
        not isinstance(data, dict)
        or set(data) != {"until"}
        or type(data["until"]) not in (int, float)
        or not 0 < data["until"] <= 253402300799
    ):
        raise ValueError("Invalid snooze settings. Run ollie notifications resume.")
    return data["until"] if data["until"] > time.time() else None


def start(minutes: int) -> float:
    if type(minutes) is not int or not 1 <= minutes <= MAX_MINUTES:
        raise ValueError("Choose snooze length between 1 and 1440 minutes.")
    until = time.time() + minutes * 60
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump({"until": until}, stream)
            stream.close()
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)
    return until


def resume() -> None:
    path().unlink(missing_ok=True)


def display(until: float) -> str:
    return datetime.fromtimestamp(until).astimezone().strftime("%Y-%m-%d %H:%M %Z")
