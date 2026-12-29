"""Private local event history and live notification preferences."""

import os
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import quiet, snooze

SOURCES = ("ai", "personal", "classic")
MAX_EVENTS = 10_000
RETENTION_SECONDS = 30 * 86400


@dataclass(frozen=True)
class Event:
    sound: str
    source: str
    score: float


def path() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return base / "ollie" / "events.sqlite3"


@contextmanager
def _database(*, create: bool = False, timeout: float = 2):
    file = path()
    if create:
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    elif not file.exists():
        yield None
        return
    if file.is_symlink():
        raise ValueError("Refusing to use a linked history database.")
    # Open existing files without inadvertently recreating a removed database.
    uri = file.absolute().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA foreign_keys=ON")
        if create:
            db.execute(
                """CREATE TABLE IF NOT EXISTS preferences (
                    id INTEGER PRIMARY KEY CHECK (id=1),
                    recording INTEGER NOT NULL DEFAULT 0,
                    muted INTEGER NOT NULL DEFAULT 0
                )"""
            )
            db.execute("INSERT OR IGNORE INTO preferences(id) VALUES (1)")
            db.execute(
                """CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    sound TEXT NOT NULL,
                    source TEXT NOT NULL,
                    score REAL NOT NULL
                )"""
            )
        yield db


def _preferences(db: sqlite3.Connection | None) -> tuple[bool, bool]:
    if db is None:
        return False, False
    row = db.execute("SELECT recording, muted FROM preferences WHERE id=1").fetchone()
    if row is None:
        raise sqlite3.DatabaseError(
            "Missing history preferences. Run ollie history enable or disable."
        )
    return bool(row["recording"]), bool(row["muted"])


def preferences() -> tuple[bool, bool]:
    with _database() as db:
        return _preferences(db)


def set_recording(enabled: bool) -> None:
    with _database(create=True) as db:
        db.execute("UPDATE preferences SET recording=? WHERE id=1", (int(enabled),))


def set_muted(muted: bool) -> None:
    with _database(create=True) as db:
        db.execute("UPDATE preferences SET muted=? WHERE id=1", (int(muted),))


def _prune(db, now: float) -> None:
    db.execute("DELETE FROM events WHERE timestamp < ?", (now - RETENTION_SECONDS,))
    db.execute(
        "DELETE FROM events WHERE id <= (SELECT id FROM events ORDER BY id DESC "
        "LIMIT 1 OFFSET ?)",
        (MAX_EVENTS,),
    )


def _snoozed() -> bool:
    try:
        return snooze.deadline() is not None or quiet.active()
    except (OSError, ValueError, OverflowError):
        return True


def observe(events: Sequence[Event]) -> bool:
    """Store confirmed events if enabled and return whether desktop alerts are allowed.

    A database issue must not stop audio capture. Keep the desktop quiet if its
    notification preference cannot be read.
    """
    try:
        with _database(timeout=0.05) as db:
            if db is None:
                return not _snoozed()
            db.execute("BEGIN IMMEDIATE")
            recording, muted = _preferences(db)
            if recording and events:
                now = time.time()
                db.executemany(
                    "INSERT INTO events(timestamp,sound,source,score) VALUES (?,?,?,?)",
                    [(now, e.sound, e.source, float(e.score)) for e in events],
                )
                _prune(db, now)
            # Check separately after recording so invalid snooze cannot discard events.
            return not muted and not _snoozed()
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Ollie history unavailable; desktop alerts skipped: {exc}", flush=True)
        return False


def desktop_allowed() -> bool:
    """Recheck immediately before delivering a queued desktop notification."""
    try:
        with _database(timeout=0.05) as db:
            return not _preferences(db)[1] and not _snoozed()
    except (OSError, ValueError, sqlite3.Error):
        return False


def recent(
    *,
    limit: int = 50,
    sound: str | None = None,
    source: str | None = None,
    hours: float | None = None,
) -> list[dict]:
    if not 1 <= limit <= MAX_EVENTS:
        raise ValueError(f"Choose an event limit from 1 to {MAX_EVENTS}.")
    if source is not None and source not in SOURCES:
        raise ValueError("Unknown event source.")
    if hours is not None and not 0 < hours <= 720:
        raise ValueError("Choose hours above 0 and at most 720.")
    cutoff = time.time() - (RETENTION_SECONDS if hours is None else hours * 3600)
    conditions = ["timestamp >= ?"]
    params = [cutoff]
    if sound is not None:
        conditions.append("sound = ? COLLATE NOCASE")
        params.append(sound)
    if source is not None:
        conditions.append("source = ?")
        params.append(source)
    with _database() as db:
        if db is None:
            return []
        query = (
            "SELECT id,timestamp,sound,source,score FROM events WHERE "
            + " AND ".join(conditions)
            + " ORDER BY id DESC LIMIT ?"
        )
        return [dict(row) for row in db.execute(query, (*params, limit))]


def clear() -> int:
    with _database() as db:
        if db is None:
            return 0
        return db.execute("DELETE FROM events").rowcount
