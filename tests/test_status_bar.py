import json

from ollie import history, runtime, status_bar
from ollie.cli import main


def test_waybar_status_read_only(monkeypatch, capsys):
    monkeypatch.setattr(
        runtime, "status", lambda: {"state": "processing", "frames": 10, "gaps": 0}
    )
    assert main(["status-bar"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["class"] == ["processing"]
    assert not history.path().exists()


def test_waybar_private_by_default(monkeypatch):
    monkeypatch.setattr(runtime, "status", lambda: {"state": "unavailable"})
    history.set_recording(True)
    history.observe([history.Event("<Bell>", "ai", 0.8)])
    history.set_muted(True)
    default = status_bar.report()
    assert "muted" in default["class"]
    assert "Bell" not in default["tooltip"]
    assert "&lt;Bell&gt;" in status_bar.report(last_event=True)["tooltip"]
    history.set_recording(False)
    assert "Bell" not in status_bar.report(last_event=True)["tooltip"]
