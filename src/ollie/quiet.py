"""Daily desktop-notification quiet hours using the current local wall clock."""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from tempfile import NamedTemporaryFile

from . import snooze


def path():
    return snooze.path().with_name("quiet-hours.json")


def minutes(value: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(
        r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value
    ):
        raise ValueError("Use 24-hour HH:MM time.")
    hour, minute = map(int, value.split(":"))
    return 60 * hour + minute


@dataclass(frozen=True)
class Schedule:
    start: str
    end: str

    def __post_init__(self):
        if minutes(self.start) == minutes(self.end):
            raise ValueError("Quiet hours must have different start and end times.")

    def active(self, now: datetime | None = None) -> bool:
        now = datetime.now().astimezone() if now is None else now
        current = now.hour * 60 + now.minute
        start, end = minutes(self.start), minutes(self.end)
        return start <= current < end if start < end else current >= start or current < end


def load() -> Schedule | None:
    file = path()
    if file.is_symlink():
        raise ValueError("Refusing linked quiet hours file.")
    try:
        data = json.loads(file.read_bytes())
    except FileNotFoundError:
        return None
    if not isinstance(data, dict) or set(data) != {"start", "end"}:
        raise ValueError("Invalid quiet hours. Run ollie quiet off.")
    return Schedule(**data)


def set_hours(start: str, end: str) -> Schedule:
    schedule = Schedule(start, end)
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as stream:
        from pathlib import Path

        temp = Path(stream.name)
        try:
            json.dump({"start": schedule.start, "end": schedule.end}, stream)
            stream.close()
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)
    return schedule


def off():
    path().unlink(missing_ok=True)


def active() -> bool:
    schedule = load()
    return schedule is not None and schedule.active()


def description() -> str:
    schedule = load()
    if schedule is None:
        return "Quiet hours off"
    status = "active" if schedule.active() else "inactive"
    return f"Quiet hours {schedule.start}–{schedule.end} ({status}, local time)"
