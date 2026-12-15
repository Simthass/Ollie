"""Persistent per-label preferences and temporary overrides for AI listening."""

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .catalog import watch_indices

DEFAULT_WATCH = ("Doorbell", "Ding-dong", "Knock")
AI_THRESHOLD = 0.35
COOLDOWN = 6.0
MODES = ("balanced", "strict", "instant")


@dataclass(frozen=True)
class Rule:
    threshold: float = AI_THRESHOLD
    cooldown: float = COOLDOWN
    desktop: bool = True
    mode: str = "balanced"

    def __post_init__(self) -> None:
        if type(self.threshold) not in (int, float) or not 0 < self.threshold <= 1:
            raise ValueError("Threshold must be above 0 and at most 1.")
        if type(self.cooldown) not in (int, float) or not 0 <= self.cooldown <= 86400:
            raise ValueError("Cooldown must be between 0 and 86400 seconds.")
        if self.mode not in MODES:
            raise ValueError("Choose balanced, strict or instant mode.")
        if not isinstance(self.desktop, bool):
            raise ValueError("Desktop must be true or false.")


def path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "ollie" / "rules.json"


def load(labels: Sequence[str]) -> dict[str, Rule]:
    file = path()
    try:
        data = json.loads(file.read_bytes())
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object of sound rules.")
        result = {}
        for name, values in data.items():
            if name not in labels or not isinstance(values, dict):
                raise ValueError(f"Invalid sound or rule {name!r}.")
            result[name] = Rule(**values)
        return result
    except FileNotFoundError:
        return dict.fromkeys(DEFAULT_WATCH, Rule())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid settings in {file}. Fix it or run ollie rules reset. {exc}"
        ) from exc


def save(settings: dict[str, Rule]) -> None:
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {name: asdict(rule) for name, rule in settings.items()}
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=file.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)


def update(
    labels: Sequence[str], targets: Sequence[str], *, remove: bool = False, **changes
) -> dict[str, Rule]:
    settings = load(labels)
    indices = watch_indices(labels, targets)
    changes = {key: value for key, value in changes.items() if value is not None}
    for i in indices:
        name = labels[i]
        if remove:
            settings.pop(name, None)
        else:
            settings[name] = replace(settings.get(name, Rule()), **changes)
    save(settings)
    return settings


def resolve(
    labels: Sequence[str],
    watch: Sequence[str],
    threshold: float | None,
    mode: str | None = None,
) -> dict[int, Rule]:
    """Explicit options apply for this run only. Preserve other per-sound settings."""
    saved = load(labels)
    if not saved and not watch:
        raise ValueError("No AI sounds selected. Run ollie rules set Knock or use --watch.")
    result = {}
    for index in watch_indices(labels, watch or list(saved)):
        rule = saved.get(labels[index], Rule())
        if threshold is not None:
            rule = replace(rule, threshold=threshold)
        result[index] = rule if mode is None else replace(rule, mode=mode)
    return result
