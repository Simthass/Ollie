"""Read-only JSON status for Waybar and other Linux status-bar integrations."""

import html
import sqlite3

from . import alert_budget, history, quiet, runtime, snooze

TITLES = {
    "processing": "Listening",
    "waiting": "Starting",
    "degraded": "Degraded",
    "stale": "Stale",
    "unavailable": "Idle",
}


def report(*, last_event: bool = False) -> dict:
    health = runtime.status()
    state = health["state"]
    title = TITLES.get(state, "Unknown")
    classes = [state]
    details = [f"Capture: {title}"]
    if "frames" in health:
        details.append(f"Frames: {health['frames']} | gaps: {health['gaps']}")
    try:
        recording, muted = history.preferences()
        snoozed = snooze.deadline() is not None
        quiet_now = quiet.active()
        limit = alert_budget.configured()
        if muted or snoozed or quiet_now:
            classes.append("muted")
            reasons = [
                name
                for name, enabled in (
                    ("mute", muted),
                    ("snooze", snoozed),
                    ("quiet hours", quiet_now),
                )
                if enabled
            ]
            details.append("Alerts suppressed: " + ", ".join(reasons))
        else:
            details.append("Alerts enabled")
        details.append(f"Popup budget: {limit}/min" if limit else "Popup budget: unlimited")
        details.append("History: on" if recording else "History: off")
        if last_event and recording:
            events = history.recent(limit=1)
            if events:
                details.append(f"Last detection: {events[0]['sound']}")
    except sqlite3.Error:
        classes.append("error")
        details.append("History unavailable")
    except (OSError, ValueError, OverflowError):
        classes.append("error")
        details.append("Preferences unavailable")
    # Waybar interprets Pango markup. Escape all dynamic text.
    return {
        "text": "Ollie · " + title + (" · muted" if "muted" in classes else ""),
        "tooltip": "\n".join(html.escape(line) for line in details),
        "class": classes,
        "alt": state,
    }
