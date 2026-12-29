"""Opt-in human review of detected events, with no automatic model changes."""

import time
from collections import Counter

from . import history

VERDICTS = ("correct", "incorrect", "clear")


def _exists(db):
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'"
        ).fetchone()
        is not None
    )


def mark(event_id: int, verdict: str) -> None:
    if type(event_id) is not int or event_id < 1 or verdict not in VERDICTS:
        raise ValueError("Choose a valid event ID and verdict.")
    with history._database() as db:
        if db is None:
            raise ValueError("No saved events.")
        db.execute("BEGIN IMMEDIATE")
        if not db.execute(
            "SELECT 1 FROM events WHERE id=? AND timestamp>=?",
            (event_id, time.time() - history.RETENTION_SECONDS),
        ).fetchone():
            raise ValueError("Event is missing or expired.")
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
            verdict TEXT NOT NULL CHECK(verdict IN ('correct','incorrect'))
        )""")
        if verdict == "clear":
            db.execute("DELETE FROM feedback WHERE event_id=?", (event_id,))
        else:
            db.execute(
                "INSERT INTO feedback(event_id,verdict) VALUES(?,?) "
                "ON CONFLICT(event_id) DO UPDATE SET verdict=excluded.verdict",
                (event_id, verdict),
            )


def reviewed(hours: float = 24, limit: int = 100) -> list[dict]:
    if not 0 < hours <= 720 or not 1 <= limit <= history.MAX_EVENTS:
        raise ValueError("Choose hours in (0,720] and limit in [1,10000].")
    with history._database() as db:
        if db is None:
            return []
        join = "LEFT JOIN feedback f ON e.id=f.event_id" if _exists(db) else ""
        verdict = "f.verdict" if join else "NULL"
        return [
            dict(row)
            for row in db.execute(
                f"SELECT e.id,e.timestamp,e.sound,e.source,e.score,{verdict} AS verdict "
                f"FROM events e {join} WHERE e.timestamp>=? ORDER BY e.id DESC LIMIT ?",
                (time.time() - hours * 3600, limit),
            )
        ]


def summary(hours: float = 24) -> dict:
    events = reviewed(hours, history.MAX_EVENTS)
    grouped = {}
    for event in events:
        key = (event["source"], event["sound"])
        grouped.setdefault(key, Counter())[event["verdict"] or "unreviewed"] += 1
    result = []
    for (source, sound), counts in sorted(grouped.items()):
        correct, incorrect = counts["correct"], counts["incorrect"]
        result.append(
            {
                "source": source,
                "sound": sound,
                "correct": correct,
                "incorrect": incorrect,
                "unreviewed": counts["unreviewed"],
                "reviewed_precision": correct / (correct + incorrect)
                if correct + incorrect
                else None,
            }
        )
    return {"events": len(events), "sounds": result}
