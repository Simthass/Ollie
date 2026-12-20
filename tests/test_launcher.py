import pytest

from ollie import launcher
from ollie.cli import main


def test_launcher_and_autostart_are_independent(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    assert main(["launcher", "install"]) == 0
    normal = launcher.path()
    auto = launcher.path(True)
    assert normal.exists()
    assert not auto.exists()
    assert " -m ollie desktop\n" in normal.read_text()
    assert main(["launcher", "install", "--autostart"]) == 0
    assert " -m ollie desktop --tray\n" in auto.read_text()
    assert main(["launcher", "remove", "--autostart"]) == 0
    assert normal.exists() and not auto.exists()
    assert main(["launcher", "remove"]) == 0
    assert not normal.exists()


def test_refuses_unmanaged_and_symlink(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    file = launcher.path()
    file.parent.mkdir()
    file.write_text("custom")
    for action in ("install", "remove"):
        with pytest.raises(ValueError):
            launcher.manage(action)
    assert file.read_text() == "custom"
    file.unlink()
    target = tmp_path / "target"
    target.write_text(launcher.MARKER + "\n")
    file.symlink_to(target)
    with pytest.raises(ValueError):
        launcher.manage("remove")
    assert target.exists()


def test_exec_escaping(monkeypatch):
    monkeypatch.setattr(launcher.sys, "executable", '/tmp/a b%$"c/python')
    text = launcher.render()
    assert 'Exec="/tmp/a b%%' in text
    assert " -m ollie desktop" in text
    assert launcher.exec_arg("/a b/python") == '"/a b/python"'
    with pytest.raises(ValueError):
        launcher.exec_arg("bad\ncommand")
