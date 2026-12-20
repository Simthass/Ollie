"""Optional Qt desktop and notification-area controls for Ollie."""

import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime


def run(*, tray_only: bool = False) -> int:
    main_guard()
    try:
        from .desktop_ui import launch
    except ImportError as exc:
        raise RuntimeError(
            "Desktop UI unavailable. Install with python -m pip install -e '.[desktop]'. "
            f"Qt import: {exc}"
        ) from exc

    return launch(tray_only=tray_only)


class Jobs:
    """One background operation at a time; UI thread polls completed results."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ollie-desktop")
        self.future: Future | None = None
        self.kind = ""

    def submit(self, kind: str, operation: Callable) -> bool:
        if self.future is not None:
            return False
        self.future = self.executor.submit(operation)
        self.kind = kind
        return True

    def take(self):
        if self.future is None or not self.future.done():
            return None
        future, kind = self.future, self.kind
        self.future = None
        self.kind = ""
        try:
            return kind, future.result(), None
        except Exception as exc:
            return kind, None, str(exc)

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def event_row(event: dict) -> tuple[str, str, str, str]:
    return (
        datetime.fromtimestamp(event["timestamp"]).astimezone().strftime("%b %d, %H:%M"),
        str(event["sound"]),
        str(event["source"]),
        f"{event['score']:.2f}",
    )


def graphical_session() -> bool:
    import os

    return bool(
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or os.environ.get("QT_QPA_PLATFORM") in ("offscreen", "minimal")
    )


def main_guard() -> None:
    if sys.platform != "linux":
        raise RuntimeError("Ollie desktop currently supports Linux.")
    if not graphical_session():
        raise RuntimeError("Open Ollie from a graphical Linux session.")
