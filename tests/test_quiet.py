from datetime import datetime

import pytest

from ollie import history, quiet


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [
        (21, 59, False),
        (22, 0, True),
        (0, 0, True),
        (6, 59, True),
        (7, 0, False),
    ],
)
def test_overnight(hour, minute, expected):
    assert (
        quiet.Schedule("22:00", "07:00").active(datetime(2026, 1, 1, hour, minute)) == expected
    )


def test_invalid_times():
    for start, end in [("7:00", "08:00"), ("24:00", "08:00"), ("08:00", "08:00")]:
        with pytest.raises(ValueError):
            quiet.set_hours(start, end)


def test_quiet_preserves_history(monkeypatch):
    quiet.set_hours("10:00", "11:00")
    monkeypatch.setattr(quiet.Schedule, "active", lambda self: True)
    history.set_recording(True)
    assert not history.observe([history.Event("Bell", "ai", 0.8)])
    assert len(history.recent()) == 1
    assert not history.desktop_allowed()
    quiet.off()
    assert history.desktop_allowed()
    quiet.path().write_text("bad")
    assert not history.desktop_allowed()
