import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from ollie import audio, cli, service


@pytest.fixture
def manager(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(service.subprocess, "run", run)
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    return run


def command(*args, binary="systemctl"):
    return call(["/usr/bin/" + binary, "--user", *args], check=False)


def test_install_does_not_start_or_enable(manager):
    assert cli.main(["service", "install"]) == 0
    path = service.unit_path()
    content = path.read_text()
    assert content.startswith(service.MARKER)
    assert f'ExecStart=:"{sys.executable}" -u -m ollie listen --ai' in content
    assert "WantedBy=graphical-session.target" in content
    assert "PartOf=graphical-session.target" in content
    assert "Restart=on-failure" in content
    assert "KillSignal=SIGINT" in content
    assert "SuccessExitStatus=130" in content
    assert "StartLimitBurst=5" in content
    assert 'Environment="XDG_DATA_HOME=' in content
    assert manager.call_args_list == [command("daemon-reload")] * 2
    assert path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "source,flags",
    [
        ("ai", "--ai"),
        ("personal", "--personal"),
        ("combined", "--ai --personal"),
        ("classic", ""),
    ],
)
def test_source_selection_and_venv_path(monkeypatch, source, flags):
    monkeypatch.setattr(sys, "executable", '/home/user/a b%$"\\c/.venv/bin/python')
    content = service.render(source, source != "classic")
    exec_line = next(line for line in content.splitlines() if line.startswith("ExecStart"))
    assert exec_line.startswith('ExecStart=:"/home/user/a b%%$\\"\\\\c/.venv/bin/python"')
    suffix = " -u -m ollie listen " + flags
    if source != "classic":
        suffix += " --denoise"
    assert exec_line.endswith(suffix)


@pytest.mark.parametrize(
    "action,args",
    [
        ("start", ("start", service.UNIT)),
        ("stop", ("stop", service.UNIT)),
        ("restart", ("restart", service.UNIT)),
        ("enable", ("enable", service.UNIT)),
        ("disable", ("disable", "--now", service.UNIT)),
        ("status", ("--no-pager", "status", service.UNIT)),
    ],
)
def test_lifecycle(manager, action, args):
    cli.main(["service", "install"])
    manager.reset_mock()
    assert cli.main(["service", action]) == 0
    assert manager.call_args_list == [command(*args)]


def test_logs_and_inactive_status(manager):
    cli.main(["service", "install"])
    manager.reset_mock()
    assert cli.main(["service", "logs"]) == 0
    assert manager.call_args_list == [
        command("--user-unit", service.UNIT, "--lines=50", "--no-pager", binary="journalctl")
    ]
    manager.return_value = subprocess.CompletedProcess([], 3)
    assert cli.main(["service", "status"]) == 3


def test_reinstall_and_uninstall_preserve_user_data(manager, tmp_path):
    data = tmp_path / "data" / "profile.npy"
    data.parent.mkdir()
    data.write_bytes(b"keep")
    cli.main(["service", "install"])
    cli.main(["service", "install", "--source", "combined", "--denoise"])
    assert "--ai --personal --denoise" in service.unit_path().read_text()
    manager.reset_mock()
    assert cli.main(["service", "uninstall"]) == 0
    assert manager.call_args_list == [
        command("disable", "--now", service.UNIT),
        command("daemon-reload"),
    ]
    assert not service.unit_path().exists()
    assert data.read_bytes() == b"keep"


@pytest.mark.parametrize("linked", [False, True])
def test_refuse_unmanaged_unit(manager, tmp_path, linked):
    path = service.unit_path()
    path.parent.mkdir(parents=True)
    other = tmp_path / "unmanaged"
    other.write_text("unrelated unit")
    if linked:
        path.symlink_to(other)
    else:
        path.write_text("unrelated unit")
    for action in ("install", "uninstall", "start"):
        with pytest.raises(ValueError):
            service.manage(action)
    manager.assert_not_called()
    assert path.read_text() == "unrelated unit"


def test_failed_user_manager_leaves_no_unit(manager):
    manager.return_value = subprocess.CompletedProcess([], 1)
    with pytest.raises(RuntimeError, match="systemd user session"):
        service.manage("install")
    assert not service.unit_path().exists()


def test_failed_stop_preserves_unit(manager):
    service.manage("install")
    manager.return_value = subprocess.CompletedProcess([], 1)
    with pytest.raises(RuntimeError):
        service.manage("uninstall")
    assert service.unit_path().exists()


def test_bad_options_and_path(manager, monkeypatch):
    with pytest.raises(ValueError):
        service.manage("install", source="classic", reduce_noise=True)
    monkeypatch.setenv("XDG_DATA_HOME", "/tmp/bad\npath")
    with pytest.raises(ValueError, match="control"):
        service.manage("install")
    manager.assert_not_called()


def test_missing_systemd(manager, monkeypatch):
    monkeypatch.setattr(service.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="systemctl"):
        service.manage("install")
    manager.assert_not_called()


def test_capture_lock_released_after_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with pytest.raises(KeyboardInterrupt), audio.capture_lock():
        with pytest.raises(RuntimeError, match="already capturing"), audio.capture_lock():
            pytest.fail("second microphone opened")
        raise KeyboardInterrupt
    with audio.capture_lock():
        lock = tmp_path / "ollie/capture.lock"
        assert lock.exists()
        assert lock.stat().st_mode & 0o077 == 0


@pytest.mark.skipif(not shutil.which("systemd-analyze"), reason="requires systemd tools")
def test_unit_syntax(tmp_path, monkeypatch):
    # Verify user units offline using the installed user-unit search path.
    path = tmp_path / service.UNIT
    path.write_text(service.render("combined", True))
    user_units = next(
        (p for p in (Path("/usr/lib/systemd/user"), Path("/lib/systemd/user")) if p.exists()),
        None,
    )
    if user_units is None:
        pytest.skip("systemd user units unavailable")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("SYSTEMD_UNIT_PATH", f"{tmp_path}:{user_units}")
    result = subprocess.run(
        ["systemd-analyze", "--user", "verify", "--man=no", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
