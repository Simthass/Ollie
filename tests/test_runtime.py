from ollie import runtime


def test_live_heartbeat_and_staleness(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    clock = [20.0]
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runtime, "boot_id", lambda: "boot")
    assert runtime.status()["state"] == "unavailable"
    with runtime.session("ai") as beat:
        assert runtime.status()["state"] == "waiting"
        clock[0] += 2
        beat.tick()
        assert runtime.status()["state"] == "processing"
        clock[0] += 2
        beat.tick(gap=True)
        assert runtime.status()["gaps"] == 1
        clock[0] += 10
        beat.tick(gap=True)
        assert runtime.status()["state"] == "degraded"
        clock[0] += 10
        assert runtime.status()["state"] == "stale"
    assert runtime.status()["state"] == "unavailable"


def test_corrupt_status(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    runtime.path().parent.mkdir()
    runtime.path().write_text("{}")
    assert runtime.status()["state"] == "unavailable"


def test_previous_boot(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with runtime.session("classic"):
        monkeypatch.setattr(runtime, "boot_id", lambda: "new")
        assert runtime.status()["state"] == "stale"
