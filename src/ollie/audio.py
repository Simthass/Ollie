"""Linux microphone and desktop notification adapters."""

import fcntl
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

from . import history
from .preprocessing import RATE, MicrophoneReader, validate_format


def _input_format(sd) -> tuple[int, int]:
    """Prefer direct capture, then try the default device's native format."""
    try:
        sd.check_input_settings(samplerate=RATE, channels=1, dtype="float32")
        return RATE, 1
    except sd.PortAudioError:
        device = sd.query_devices(kind="input")
    rate = round(device["default_samplerate"])
    validate_format(rate, 1)
    for channels in (1, 2):
        if channels > device["max_input_channels"]:
            break
        try:
            sd.check_input_settings(samplerate=rate, channels=channels, dtype="float32")
            return rate, channels
        except sd.PortAudioError:
            continue
    raise RuntimeError("No compatible mono or stereo format on the default microphone.")


@contextmanager
def capture_lock():
    """Allow one Ollie microphone stream per user. Keep the lock inode stable."""
    base = (
        Path(
            os.environ.get("XDG_RUNTIME_DIR")
            or os.environ.get("XDG_CACHE_HOME")
            or Path.home() / ".cache"
        )
        / "ollie"
    )
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(base / "capture.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Ollie is already capturing audio. Stop the other listener or run "
                "ollie service stop."
            ) from exc
        yield
    finally:
        os.close(fd)


@contextmanager
def microphone():
    with capture_lock(), _microphone() as stream:
        yield stream


@contextmanager
def _microphone():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install PortAudio and sounddevice to use the microphone.") from exc
    try:
        rate, channels = _input_format(sd)
        with sd.InputStream(samplerate=rate, channels=channels, dtype="float32") as stream:
            print(
                f"Microphone active ({rate} Hz, {channels} ch). Press Ctrl+C to stop.",
                flush=True,
            )
            yield MicrophoneReader(stream, rate, channels)
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Check your default microphone. {exc}") from exc


def notify(name: str, score: float) -> None:
    print(f"Detected {name} • similarity {score:.2f}", flush=True)
    if history.observe([history.Event(name, "classic", score)]):
        desktop_alert(name)


def desktop_alert(name: str) -> None:
    if not history.desktop_allowed():
        return
    binary = shutil.which("notify-send")
    if binary:
        try:
            subprocess.run([binary, "Ollie", f"Detected {name}"], timeout=1, check=True)
        except (OSError, subprocess.SubprocessError):
            print("Desktop notification failed. Check your notification daemon.")
