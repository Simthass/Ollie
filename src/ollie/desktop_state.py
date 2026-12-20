"""Desktop control surface for the existing user service and local preferences."""

import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field

from . import diagnostics, history, quiet, runtime, service, snooze

TRANSITIONING = ("activating", "deactivating", "reloading")
STATES = ("active", "inactive", "failed", *TRANSITIONING)
ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)


@dataclass(frozen=True)
class ServiceState:
    state: str
    detail: str

    @property
    def can_start(self) -> bool:
        return self.state in ("inactive", "failed")

    @property
    def can_stop(self) -> bool:
        return self.state == "active"


@dataclass(frozen=True)
class Snapshot:
    listener: ServiceState
    recording: bool | None
    muted: bool | None
    events: tuple[dict, ...]
    preference_error: str = ""
    history_error: str = ""
    snoozed_until: float | None = None
    snooze_error: str = ""
    health: dict = field(default_factory=dict)
    quiet_status: str = ""


def _systemctl(*args: str, timeout: int = 3) -> subprocess.CompletedProcess:
    binary = shutil.which("systemctl")
    if binary is None:
        raise RuntimeError("systemctl is not available.")
    try:
        return subprocess.run(
            [binary, "--user", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("The systemd user manager did not respond in time.") from exc


def listener_state() -> ServiceState:
    try:
        if not service._managed(service.unit_path()):
            return ServiceState("missing", "Run ollie service install in your terminal.")
        result = _systemctl("is-active", service.UNIT)
        state = result.stdout.strip()
        if state in STATES and (state != "active" or result.returncode == 0):
            return ServiceState(state, "User service status. Audio capture is not verified.")
        return ServiceState("unavailable", "Cannot query the systemd user manager.")
    except ERRORS as exc:
        return ServiceState("unavailable", str(exc))


def snapshot() -> Snapshot:
    listener = listener_state()
    health = runtime.status()
    try:
        quiet_status = quiet.description()
    except (OSError, ValueError) as exc:
        quiet_status = f"Quiet hours unavailable; alerts suppressed: {exc}"
    try:
        recording, muted = history.preferences()
    except ERRORS as exc:
        return Snapshot(
            listener,
            None,
            None,
            (),
            preference_error=str(exc),
            health=health,
            quiet_status=quiet_status,
        )
    try:
        until, snooze_error = snooze.deadline(), ""
    except (OSError, ValueError, OverflowError) as exc:
        until, snooze_error = None, str(exc)
    try:
        events = tuple(history.recent(limit=20))
    except ERRORS as exc:
        return Snapshot(
            listener,
            recording,
            muted,
            (),
            history_error=str(exc),
            snoozed_until=until,
            snooze_error=snooze_error,
            health=health,
            quiet_status=quiet_status,
        )
    return Snapshot(
        listener,
        recording,
        muted,
        events,
        snoozed_until=until,
        snooze_error=snooze_error,
        health=health,
        quiet_status=quiet_status,
    )


def control(action: str) -> Snapshot:
    """Never install, enable, or control an unmanaged service from the UI."""
    if action not in ("start", "stop"):
        raise ValueError("Unknown listener action.")
    current = listener_state()
    allowed = current.can_start if action == "start" else current.can_stop
    if not allowed:
        raise RuntimeError(f"Cannot {action} the listener while it is {current.state}.")
    result = _systemctl(action, service.UNIT, timeout=20)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"Service {action} failed.")
    return snapshot()


def mute(enabled: bool) -> Snapshot:
    history.set_muted(enabled)
    return snapshot()


def recording(enabled: bool) -> Snapshot:
    history.set_recording(enabled)
    return snapshot()


def check_setup() -> dict:
    return diagnostics.report()


def snooze_for(minutes: int | None) -> Snapshot:
    if minutes is None:
        snooze.resume()
    else:
        snooze.start(minutes)
    return snapshot()


def set_quiet(start: str | None, end: str | None) -> Snapshot:
    if start is None or end is None:
        quiet.off()
    else:
        quiet.set_hours(start, end)
    return snapshot()
