import pytest

from ollie import history, snooze
from ollie.cli import main


def test_snooze_expires_without_touching_mute_or_history(monkeypatch):
    clock = [1000]
    monkeypatch.setattr(snooze.time, "time", lambda: clock[0])
    history.set_recording(True)
    assert snooze.start(1) == 1060
    assert not history.observe([history.Event("Knock", "ai", 0.8)])
    assert not history.desktop_allowed()
    assert len(history.recent()) == 1
    clock[0] = 1060
    assert history.desktop_allowed()
    history.set_muted(True)
    snooze.start(1)
    snooze.resume()
    assert not history.desktop_allowed()


def test_snooze_without_database_and_repair():
    snooze.start(10)
    assert not history.desktop_allowed()
    assert not history.path().exists()
    snooze.path().write_text("broken")
    assert not history.desktop_allowed()
    assert not history.observe([])
    assert main(["notifications", "resume"]) == 0
    assert history.desktop_allowed()


@pytest.mark.parametrize("minutes", [0, -1, 1441, 2.5, True])
def test_invalid_duration(minutes):
    with pytest.raises(ValueError):
        snooze.start(minutes)
