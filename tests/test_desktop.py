import subprocess
import threading
import time

import pytest

from ollie import desktop, history, service
from ollie import desktop_state as state


@pytest.fixture
def managed(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    unit = service.unit_path()
    unit.parent.mkdir(parents=True)
    unit.write_text(service.MARKER + "\n")
    return unit


@pytest.mark.parametrize(
    ("name", "code", "start", "stop"),
    [
        ("active", 0, False, True),
        ("inactive", 3, True, False),
        ("failed", 3, True, False),
        ("activating", 3, False, False),
        ("deactivating", 3, False, False),
        ("unknown", 4, False, False),
        ("active", 1, False, False),
    ],
)
def test_service_states(monkeypatch, managed, name, code, start, stop):
    monkeypatch.setattr(
        state,
        "_systemctl",
        lambda *args: subprocess.CompletedProcess(args, code, stdout=name, stderr=""),
    )
    result = state.listener_state()
    assert result.can_start == start
    assert result.can_stop == stop


def test_missing_and_unmanaged_never_called(monkeypatch, managed):
    managed.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("systemctl must not be called")

    monkeypatch.setattr(state, "_systemctl", unexpected)
    assert state.listener_state().state == "missing"
    with pytest.raises(RuntimeError):
        state.control("start")
    managed.write_text("custom unit")
    assert state.listener_state().state == "unavailable"
    with pytest.raises(RuntimeError):
        state.control("stop")


def test_control_only_valid_actions(monkeypatch, managed):
    calls = []

    def systemctl(*args, timeout=3):
        calls.append((args, timeout))
        return subprocess.CompletedProcess(
            args, 0, stdout="active" if len(calls) > 1 else "inactive", stderr=""
        )

    monkeypatch.setattr(state, "_systemctl", systemctl)
    monkeypatch.setattr(history, "preferences", lambda: (False, False))
    monkeypatch.setattr(history, "recent", lambda **kw: [])
    with pytest.raises(ValueError):
        state.control("enable")
    result = state.control("start")
    assert result.listener.state == "active"
    assert calls == [
        (("is-active", service.UNIT), 3),
        (("start", service.UNIT), 20),
        (("is-active", service.UNIT), 3),
    ]


def test_systemctl_timeout(monkeypatch):
    monkeypatch.setattr(state.shutil, "which", lambda name: "/bin/systemctl")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 3)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="did not respond"):
        state._systemctl("is-active", service.UNIT)


def test_snapshot_preferences_are_shared(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(state, "listener_state", lambda: state.ServiceState("inactive", ""))
    assert state.snapshot().events == ()
    assert not history.path().exists()
    assert state.mute(True).muted
    assert history.preferences() == (False, True)
    assert state.recording(True).recording
    assert history.preferences() == (True, True)
    assert not history.observe([history.Event("Doorbell", "ai", 0.9)])
    assert state.snapshot().events[0]["sound"] == "Doorbell"
    assert not state.recording(False).recording
    assert len(state.snapshot().events) == 1


def test_preferences_error_disables_controls(monkeypatch):
    def fail():
        raise ValueError("broken preferences")

    monkeypatch.setattr(state, "listener_state", lambda: state.ServiceState("active", ""))
    monkeypatch.setattr(history, "preferences", fail)
    result = state.snapshot()
    assert result.muted is None and result.recording is None
    assert result.preference_error == "broken preferences"


def test_jobs_are_serial_and_errors_recover():
    jobs = desktop.Jobs()
    gate = threading.Event()
    try:
        assert jobs.submit("first", lambda: gate.wait(2))
        assert not jobs.submit("second", lambda: None)
        assert jobs.take() is None
        gate.set()
        jobs.future.result(timeout=2)
        assert jobs.take() == ("first", True, None)

        def fail():
            raise RuntimeError("failure")

        assert jobs.submit("second", fail)
        with pytest.raises(RuntimeError):
            jobs.future.result(timeout=2)
        assert jobs.take() == ("second", None, "failure")
        assert jobs.submit("third", lambda: 3)
        jobs.future.result(timeout=2)
        assert jobs.take() == ("third", 3, None)
    finally:
        gate.set()
        jobs.close()


def test_cli_desktop_lazy_import(monkeypatch):
    from ollie.cli import main

    calls = []
    monkeypatch.setattr(desktop, "run", lambda **kw: calls.append(kw) or 0)
    assert main(["desktop", "--tray"]) == 0
    assert calls == [{"tray_only": True}]


def test_qt_controls_offscreen(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    from ollie.desktop_ui import Window

    app = qt.QApplication.instance() or qt.QApplication([])
    inactive = state.Snapshot(state.ServiceState("inactive", ""), False, False, ())
    active = state.Snapshot(state.ServiceState("active", ""), False, False, ())
    calls = []
    monkeypatch.setattr(state, "snapshot", lambda: inactive)
    monkeypatch.setattr(state, "control", lambda action: calls.append(action) or active)
    window = Window(app)

    def settle():
        deadline = time.monotonic() + 3
        while window.jobs.future is not None and time.monotonic() < deadline:
            app.processEvents()
            window.collect()
            time.sleep(0.01)
        assert window.jobs.future is None

    try:
        settle()
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        window.start_button.click()
        settle()
        assert calls == ["start"]
        assert window.status.text() == "Service running"
        assert window.stop_button.isEnabled()
        assert not window.start_action.isEnabled()
        window.render(
            state.Snapshot(
                state.ServiceState("active", ""),
                True,
                True,
                ({"timestamp": 1700000000, "sound": "Doorbell", "source": "ai", "score": 0.9},),
            )
        )
        assert window.table.item(0, 1).text() == "Doorbell"
    finally:
        window.poll.stop()
        window.refresh_timer.stop()
        window.jobs.close()
        window.tray.hide()
        window.deleteLater()
        app.processEvents()
