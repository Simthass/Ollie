"""Input discovery and persistent selection using PortAudio device identities."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

Selector = int | str | None


@dataclass(frozen=True)
class Identity:
    name: str
    host_api: str


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    host_api: str
    channels: int
    rate: float
    default: bool

    @property
    def identity(self) -> Identity:
        return Identity(self.name, self.host_api)


def backend():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install PortAudio and sounddevice to use audio devices.") from exc
    return sd


def inputs(sd) -> list[InputDevice]:
    """List only devices that support input. IDs are current-session indices."""
    try:
        available = sd.query_devices()
        hosts = sd.query_hostapis()
        default = sd.default.device[0]
        return [
            InputDevice(
                i,
                d["name"],
                hosts[d["hostapi"]]["name"],
                int(d["max_input_channels"]),
                float(d["default_samplerate"]),
                i == default,
            )
            for i, d in enumerate(available)
            if d["max_input_channels"] > 0
        ]
    except sd.PortAudioError as exc:
        raise RuntimeError(
            f"Cannot enumerate audio inputs. Check your audio system. {exc}"
        ) from exc


def path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "ollie" / "input.json"


def preference() -> Identity | None:
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise ValueError("Invalid audio preference. Run ollie devices reset.") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"name", "host_api"}
        or any(not isinstance(v, str) or not v for v in data.values())
    ):
        raise ValueError("Invalid audio preference. Run ollie devices reset.")
    return Identity(**data)


def selector(value: str) -> int | str:
    if value == "default":
        return value
    try:
        index = int(value)
        if index >= 0:
            return index
    except ValueError:
        pass
    raise ValueError("Choose a nonnegative input ID from ollie devices list, or default.")


def select(available: list[InputDevice], override: Selector = None) -> InputDevice:
    if override is not None and override != "default" and type(override) is not int:
        raise ValueError("Choose a numeric input ID or default.")
    saved = preference() if override is None else None
    if isinstance(override, int):
        for device in available:
            if device.index == override:
                return device
        raise ValueError(f"Input {override} is unavailable. Run ollie devices list.")
    if saved is not None:
        matches = [device for device in available if device.identity == saved]
        if len(matches) == 1:
            return matches[0]
        reason = "ambiguous" if matches else "unavailable"
        raise ValueError(
            f"Saved input {saved.name!r} ({saved.host_api}) is {reason}. "
            "Run ollie devices list and select an input or reset."
        )
    for device in available:
        if device.default:
            return device
    raise ValueError("No default input is available. Run ollie devices list and use an input.")


def save(device: InputDevice, available: list[InputDevice]) -> None:
    if sum(d.identity == device.identity for d in available) != 1:
        raise ValueError(
            "Multiple inputs share this name and host API. Use a temporary --device ID instead."
        )
    file = path()
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=file.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(asdict(device.identity), stream, ensure_ascii=False)
            stream.write("\n")
            stream.close()
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)


def reset() -> None:
    path().unlink(missing_ok=True)
