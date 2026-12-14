"""Linux microphone and desktop notification adapters."""

import shutil
import subprocess
from contextlib import contextmanager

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
def microphone():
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
    desktop_alert(name)


def desktop_alert(name: str) -> None:
    binary = shutil.which("notify-send")
    if binary:
        try:
            subprocess.run([binary, "Ollie", f"Detected {name}"], timeout=1, check=True)
        except (OSError, subprocess.SubprocessError):
            print("Desktop notification failed. Check your notification daemon.")
