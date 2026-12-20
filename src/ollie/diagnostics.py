"""Read-only local diagnostics. Never opens the microphone or sends notifications."""

import os
import platform
import shutil
import sqlite3
import subprocess
import time
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from . import devices, history, models, rules, service
from .audio import _input_format
from .preprocessing import RATE
from .yamnet import Yamnet, load_labels


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    action: str | None = None


def _input(override: devices.Selector) -> Check:
    try:
        sd = devices.backend()
        available = devices.inputs(sd)
        chosen = devices.select(available, override)
        try:
            rate, channels = _input_format(sd, chosen.index)
        except sd.PortAudioError as exc:
            raise RuntimeError("Input format check failed.") from exc
        return Check(
            "input",
            "pass",
            f"{chosen.name} ({chosen.host_api}), {rate} Hz, "
            f"{channels} ch; {len(available)} inputs; capture not tested",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return Check("input", "fail", str(exc), "ollie devices list")


def _model(verify: bool) -> list[Check]:
    result = []
    try:
        runtime = version("onnxruntime")
        result.append(Check("runtime", "pass", f"ONNX Runtime {runtime} installed"))
    except PackageNotFoundError:
        result.append(
            Check(
                "runtime",
                "fail" if verify else "warn",
                "AI runtime not installed",
                "python -m pip install -e '.[ai]'",
            )
        )
    try:
        state = models.status()
    except OSError as exc:
        state = f"unreadable: {exc}"
    if state != "verified":
        result.append(
            Check(
                "model",
                "warn" if state == "missing" and not verify else "fail",
                f"YAMNet {state}",
                "ollie model install",
            )
        )
        return result
    result.append(Check("model", "pass", "YAMNet file integrity verified"))
    try:
        saved = rules.load(load_labels())
        result.append(Check("rules", "pass", f"{len(saved)} watched AI labels"))
    except (OSError, ValueError) as exc:
        result.append(Check("rules", "fail", str(exc), "ollie rules list"))
    if verify:
        try:
            engine = Yamnet()
            start = time.perf_counter()
            label, score = engine.classify(np.zeros(RATE, dtype="f"), 1)[0]
            elapsed = (time.perf_counter() - start) * 1000
            if label != "Silence":
                raise RuntimeError(f"Unexpected top label {label!r}.")
            result.append(Check("inference", "pass", f"Silence {score:.3f}, {elapsed:.2f} ms"))
        except (OSError, ValueError, RuntimeError) as exc:
            result.append(Check("inference", "fail", str(exc), "ollie model verify"))
    return result


def _notifications() -> Check:
    binary = shutil.which("notify-send")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    bus_hint = bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS")) or bool(
        runtime and (Path(runtime) / "bus").exists()
    )
    if not binary:
        return Check("notifications", "warn", "notify-send not found", "Install libnotify.")
    if not bus_hint:
        return Check(
            "notifications",
            "warn",
            "No desktop session bus detected",
            "Run Ollie inside your graphical session.",
        )
    return Check(
        "notifications", "pass", "notify-send and session bus hint present; delivery not tested"
    )


def _service() -> Check:
    try:
        if not service._managed(service.unit_path()):
            return Check(
                "service",
                "warn",
                "Optional user service is not installed",
                "ollie service install",
            )
    except (ValueError, OSError) as exc:
        return Check("service", "fail", str(exc))
    binary = shutil.which("systemctl")
    if binary is None:
        return Check("service", "warn", "systemctl is unavailable")
    try:
        result = subprocess.run(
            [binary, "--user", "is-active", service.UNIT],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check("service", "warn", f"Cannot query user manager: {exc}")
    state = result.stdout.strip()
    if result.returncode == 0 and state == "active":
        return Check("service", "pass", "User service active; microphone not tested")
    if state == "failed":
        return Check("service", "fail", "User service failed", "ollie service logs")
    if state in ("inactive", "activating", "deactivating", "reloading"):
        return Check("service", "warn", f"User service {state}", "ollie service status")
    return Check(
        "service", "warn", "User manager or service state unavailable", "ollie service status"
    )


def report(device: devices.Selector = None, *, verify: bool = False) -> dict:
    checks = [
        Check(
            "system",
            "pass",
            f"{platform.system()} {platform.release()} "
            f"({platform.machine()}), Python {platform.python_version()}, "
            f"Ollie {version('ollie-desktop')}",
        ),
        _input(device),
        *_model(verify),
        _notifications(),
        _service(),
    ]
    try:
        recording, muted = history.preferences()
        checks.append(
            Check(
                "preferences",
                "pass",
                f"History {'on' if recording else 'off'}, "
                f"desktop notifications {'muted' if muted else 'enabled'}",
            )
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        checks.append(Check("preferences", "fail", str(exc), "ollie history status"))
    summary = {
        status: sum(c.status == status for c in checks) for status in ("pass", "warn", "fail")
    }
    return {"checks": [asdict(check) for check in checks], "summary": summary}
