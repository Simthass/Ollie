"""Ephemeral, audio-free capture health information for local diagnostics."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

INTERVAL = 2.0
STALE_AFTER = 8.0


def path() -> Path:
    base = Path(
        os.environ.get("XDG_RUNTIME_DIR")
        or os.environ.get("XDG_STATE_HOME")
        or Path.home() / ".local/state"
    )
    return base / "ollie" / "listener-health.json"


def boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


class Heartbeat:
    def __init__(self, source: str):
        self.source = source
        self.started = time.monotonic()
        self.last_write = float("-inf")
        self.last_frame: float | None = None
        self.frames = 0
        self.gaps = 0
        self.warned = False

    def tick(self, *, gap: bool = False, initial: bool = False) -> None:
        now = time.monotonic()
        if gap:
            self.gaps += 1
        elif not initial:
            self.frames += 1
            self.last_frame = now
        if now - self.last_write < INTERVAL:
            return
        self.last_write = now
        try:
            file = path()
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            data = {
                "boot_id": boot_id(),
                "pid": os.getpid(),
                "source": self.source,
                "started": self.started,
                "updated": now,
                "last_frame": self.last_frame,
                "frames": self.frames,
                "gaps": self.gaps,
            }
            with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    json.dump(data, stream, allow_nan=False)
                    stream.close()
                    temp.replace(file)
                finally:
                    temp.unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            if not self.warned:
                print(f"Listener health unavailable: {exc}", flush=True)
                self.warned = True


@contextmanager
def session(source: str):
    """Call only while holding the microphone capture lock."""
    heartbeat = Heartbeat(source)
    heartbeat.tick(initial=True)
    try:
        yield heartbeat
    finally:
        try:
            path().unlink(missing_ok=True)
        except OSError:
            pass


def status() -> dict:
    """Freshness uses the monotonic clock and boot identity, not wall time."""
    try:
        file = path()
        if file.is_symlink():
            raise ValueError("Refusing linked listener health file.")
        data = json.loads(file.read_bytes())
        now = time.monotonic()
        if data["boot_id"] != boot_id():
            return {"state": "stale"}
        updated = data["updated"]
        started = data["started"]
        last = data["last_frame"]
        if not 0 <= started <= updated <= now:
            raise ValueError("Invalid heartbeat timestamps.")
        if last is not None and not started <= last <= updated:
            raise ValueError("Invalid capture timestamps.")
        if data["source"] not in ("ai", "personal", "combined", "classic"):
            raise ValueError("Unknown listener source.")
        if any(type(data[key]) is not int or data[key] < 0 for key in ("frames", "gaps")):
            raise ValueError("Invalid capture counters.")
        if type(data["pid"]) is not int or data["pid"] <= 0:
            raise ValueError("Invalid listener PID.")
        if now - updated > STALE_AFTER:
            state = "stale"
        elif last is None:
            state = "waiting" if now - started <= STALE_AFTER else "degraded"
        elif now - last > STALE_AFTER:
            state = "degraded"
        else:
            state = "processing"
        return {
            "state": state,
            "source": data["source"],
            "pid": data["pid"],
            "frames": data["frames"],
            "gaps": data["gaps"],
            "age_seconds": round(now - updated, 2),
        }
    except FileNotFoundError:
        return {"state": "unavailable"}
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return {"state": "unavailable"}
