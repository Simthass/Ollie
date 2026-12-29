"""Optional per-listener sliding-window popup budget, independent of detections."""

import json
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from . import rules


def path() -> Path:
    return rules.path().with_name("alert-budget.json")


def configured() -> int:
    file = path()
    if file.is_symlink():
        raise ValueError("Refusing linked popup budget.")
    try:
        data = json.loads(file.read_bytes())
    except FileNotFoundError:
        return 0
    if not isinstance(data, dict) or set(data) != {"per_minute"}:
        raise ValueError("Invalid popup budget.")
    value = data["per_minute"]
    if type(value) is not int or not 0 <= value <= 60:
        raise ValueError("Popup budget must be between 0 and 60 per minute.")
    return value


def configure(value: int) -> None:
    if type(value) is not int or not 0 <= value <= 60:
        raise ValueError("Choose 0 (unlimited) or 1–60 popups per minute.")
    file = path()
    file.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump({"per_minute": value}, stream)
            stream.close()
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)


class Budget:
    def __init__(self):
        self.sent = deque(maxlen=60)
        self.lock = Lock()
        self.last_limit = None

    def allow(self, limit: int, now: float) -> bool:
        with self.lock:
            # A change of budget starts a fresh window; settings are live.
            if limit != self.last_limit:
                self.sent.clear()
                self.last_limit = limit
            if limit == 0:
                return True
            while self.sent and self.sent[0] <= now - 60:
                self.sent.popleft()
            if len(self.sent) >= limit:
                return False
            self.sent.append(now)
            return True


_budget = Budget()


def allow() -> bool:
    try:
        return _budget.allow(configured(), time.monotonic())
    except (OSError, ValueError):
        # Corrupt suppression settings must not unexpectedly spam the user.
        return False
