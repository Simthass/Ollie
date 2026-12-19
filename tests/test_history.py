import json
import sqlite3
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import audio, cli, history, live, personal, rules, service
from ollie.yamnet import PATCH, STRIDE

KNOCK = history.Event("Knock", "ai", 0.9)
PERSONAL = history.Event("Knock", "personal", 0.88)


def test_opt_in_and_private_file(capsys):
    assert history.observe([KNOCK])
    assert cli.main(["history", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert not history.path().exists()
    assert cli.main(["history", "enable"]) == 0
    assert history.path().stat().st_mode & 0o077 == 0
    assert history.path().parent.stat().st_mode & 0o077 == 0
    assert history.observe([KNOCK, PERSONAL])
    assert [e["source"] for e in history.recent()] == ["personal", "ai"]
    assert set(history.recent()[0]) == {"id", "timestamp", "sound", "source", "score"}


def test_disable_retains_existing_and_clear_preserves_settings():
    history.set_recording(True)
    history.observe([KNOCK])
    history.set_recording(False)
    history.observe([PERSONAL])
    assert len(history.recent()) == 1
    history.set_muted(True)
    assert history.clear() == 1
    assert history.preferences() == (False, True)
    assert history.recent() == []
    assert history.clear() == 0


def test_filters_and_retention(monkeypatch):
    clock = Mock()
    clock.time.return_value = 1_800_000_000
    monkeypatch.setattr(history, "time", clock)
    monkeypatch.setattr(history, "MAX_EVENTS", 3)
    history.set_recording(True)
    history.observe([KNOCK])
    clock.time.return_value += history.RETENTION_SECONDS + 1
    assert history.recent(limit=3) == []
    history.observe([PERSONAL])
    clock.time.return_value += 7200
    history.observe([KNOCK, PERSONAL, history.Event("Speech", "ai", 0.8)])
    results = history.recent(limit=3)
    assert [row["sound"] for row in results] == ["Speech", "Knock", "Knock"]
    assert len(history.recent(limit=3, sound="kNoCk", source="personal", hours=1)) == 1
    with sqlite3.connect(history.path()) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 3


def test_mute_persists_but_keeps_history(capsys):
    cli.main(["notifications", "mute"])
    assert history.preferences() == (False, True)
    assert not history.observe([KNOCK])
    assert history.recent() == []
    cli.main(["history", "enable"])
    assert not history.observe([KNOCK])
    assert len(history.recent()) == 1
    cli.main(["notifications", "unmute"])
    assert history.desktop_allowed()
    cli.main(["notifications", "status"])
    assert "Desktop notifications enabled" in capsys.readouterr().out


def test_json_filters(capsys):
    history.set_recording(True)
    history.observe([KNOCK, PERSONAL])
    assert cli.main(["history", "--sound", "knock", "--source", "personal", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1 and rows[0]["score"] == 0.88


@pytest.mark.parametrize(
    "flags",
    [
        ["--limit", "0"],
        ["--limit", "10001"],
        ["--hours", "nan"],
        ["--hours", "-1"],
        ["--hours", "721"],
        ["clear", "--sound", "Knock"],
    ],
)
def test_bad_options_do_not_change_state(flags):
    with pytest.raises(SystemExit) as error:
        cli.main(["history", *flags])
    assert error.value.code == 1
    assert not history.path().exists()


def test_classic_and_delivery_check(monkeypatch, capsys):
    history.set_recording(True)
    run = Mock()
    monkeypatch.setattr(audio.subprocess, "run", run)
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/notify-send")
    history.set_muted(True)
    audio.notify("Bell", 0.91)
    audio.desktop_alert("queued alert")
    run.assert_not_called()
    assert history.recent()[0]["source"] == "classic"
    assert "Detected Bell" in capsys.readouterr().out
    history.set_muted(False)
    audio.notify("Bell", 0.92)
    run.assert_called_once()
    assert len(history.recent()) == 2


@pytest.mark.parametrize("muted", [True, False])
def test_live_combined_records_filtered_events(monkeypatch, muted):
    history.set_recording(True)
    history.set_muted(muted)
    rules.save({"Knock": rules.Rule(desktop=False), "Doorbell": rules.Rule()})
    matcher = Mock(names=("Desk knock",))
    matcher.scores.return_value = np.array([0.9])
    monkeypatch.setattr(personal, "Matcher", lambda: matcher)
    engine = Mock(labels=("Knock", "Doorbell", "Speech"))
    engine.infer.return_value = np.array([[0.8, 0.5, 0.99]]), np.ones((1, 1024))
    monkeypatch.setattr(live, "Yamnet", lambda: engine)
    stream = Mock()
    stream.read.side_effect = [
        (np.zeros((n, 1), dtype="f"), False) for n in (PATCH, STRIDE, STRIDE, STRIDE)
    ] + [KeyboardInterrupt()]
    monkeypatch.setattr(live, "microphone", lambda: nullcontext(stream))
    desktop = Mock()
    monkeypatch.setattr(live, "desktop_alert", desktop)
    assert cli.main(["listen", "--ai", "--personal"]) == 130
    assert engine.infer.call_count == 4
    assert {(r["sound"], r["source"]) for r in history.recent()} == {
        ("Knock", "ai"),
        ("Doorbell", "ai"),
        ("Desk knock", "personal"),
    }
    assert len(history.recent()) == 3
    if muted:
        desktop.assert_not_called()
    else:
        desktop.assert_called_once_with("Personal · Desk knock · Doorbell")


def test_corrupt_and_busy_database_do_not_interrupt_listener(capsys):
    history.set_recording(True)
    with sqlite3.connect(history.path()) as db:
        db.execute("BEGIN EXCLUSIVE")
        assert not history.observe([KNOCK])
    assert "history unavailable" in capsys.readouterr().out
    history.path().write_bytes(b"invalid")
    assert not history.observe([KNOCK])
    assert not history.desktop_allowed()
    with pytest.raises(SystemExit):
        cli.main(["history", "--json"])


def test_custom_state_location_in_service(monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", "/home/example/my state")
    assert 'Environment="XDG_STATE_HOME=/home/example/my state"' in service.render("ai", False)


def test_missing_preferences_fails_quietly():
    history.set_muted(True)
    with sqlite3.connect(history.path()) as db:
        db.execute("DELETE FROM preferences")
    assert not history.observe([KNOCK])
    assert not history.desktop_allowed()
    history.set_muted(False)
    assert history.desktop_allowed()


def test_controls_change_during_active_listening(monkeypatch):
    rules.save({"Knock": rules.Rule(cooldown=0, mode="instant")})
    engine = Mock(labels=("Knock",))
    engine.infer.return_value = np.array([[0.95]]), None
    monkeypatch.setattr(live, "Yamnet", lambda: engine)
    stream = Mock()

    def read():
        yield np.zeros((PATCH, 1), "f"), False
        history.set_recording(True)
        history.set_muted(True)
        yield np.zeros((STRIDE, 1), "f"), False
        history.set_recording(False)
        yield np.zeros((STRIDE, 1), "f"), False
        raise KeyboardInterrupt

    reads = read()
    stream.read.side_effect = lambda _: next(reads)
    monkeypatch.setattr(live, "microphone", lambda: nullcontext(stream))
    desktop = Mock()
    monkeypatch.setattr(live, "desktop_alert", desktop)
    assert cli.main(["listen", "--ai"]) == 130
    assert engine.infer.call_count == 3
    desktop.assert_called_once_with("Knock")
    assert len(history.recent()) == 1
