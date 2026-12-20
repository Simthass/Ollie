"""Local detection summaries and portable, spreadsheet-safe event exports."""

import csv
from collections import Counter
from datetime import UTC, datetime
from typing import TextIO

from . import history


def query(hours: float = 24, source: str | None = None, sound: str | None = None):
    return history.recent(limit=history.MAX_EVENTS, hours=hours, source=source, sound=sound)


def summarize(events: list[dict]) -> dict:
    counts = Counter((event["source"], event["sound"]) for event in events)
    sources = Counter(event["source"] for event in events)
    days = Counter(
        datetime.fromtimestamp(event["timestamp"]).astimezone().date().isoformat()
        for event in events
    )
    return {
        "total": len(events),
        "sounds": [
            {"source": source, "sound": sound, "count": count}
            for (source, sound), count in sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "sources": dict(sorted(sources.items())),
        "days": dict(sorted(days.items())),
    }


def safe_cell(text: str) -> str:
    # Prevent user-named sound profiles from becoming spreadsheet formulas.
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def export_csv(events: list[dict], output: TextIO) -> None:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("timestamp_utc", "sound", "source", "score"))
    for event in events:
        writer.writerow(
            (
                datetime.fromtimestamp(event["timestamp"], UTC).isoformat(),
                safe_cell(event["sound"]),
                safe_cell(event["source"]),
                event["score"],
            )
        )
