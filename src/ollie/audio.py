"""Linux microphone and desktop notification adapters."""

import shutil
import subprocess
from contextlib import contextmanager

from .detection import RATE


@contextmanager
def microphone():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install PortAudio and sounddevice to use the microphone.") from exc
    try:
        with sd.InputStream(samplerate=RATE, channels=1, dtype="float32") as stream:
            print("Microphone active. Press Ctrl+C to stop.", flush=True)
            yield stream
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Check your default microphone and 16 kHz support. {exc}") from exc


def notify(name: str, score: float) -> None:
    print(f"Detected {name} • similarity {score:.2f}", flush=True)
    binary = shutil.which("notify-send")
    if binary:
        try:
            subprocess.run([binary, "Ollie", f"Detected {name}"], timeout=1, check=True)
        except (OSError, subprocess.SubprocessError):
            print("Desktop notification failed. Check your notification daemon.")
