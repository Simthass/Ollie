"""Opt-in systemd user service management for the Linux desktop."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

UNIT = "ollie.service"
MARKER = "# Managed by Ollie."
SOURCES = {
    "ai": ("--ai",),
    "personal": ("--personal",),
    "combined": ("--ai", "--personal"),
    "classic": (),
}


def unit_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    if not base.is_absolute():
        raise ValueError("XDG_CONFIG_HOME must be absolute.")
    return base / "systemd/user" / UNIT


def quoted(value: str) -> str:
    """Escape systemd syntax in paths without invoking a shell."""
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Service paths cannot contain control characters.")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def render(source: str, reduce_noise: bool, adaptive_noise: bool = False) -> str:
    if reduce_noise and adaptive_noise:
        raise ValueError("Choose only one noise reduction mode.")
    if source == "classic" and (reduce_noise or adaptive_noise):
        raise ValueError("Noise reduction requires YAMNet.")
    # Preserve the venv path. Resolving its Python symlink would lose the venv.
    python = Path(sys.executable).absolute()
    args = " ".join((*SOURCES[source], *(("--denoise",) if reduce_noise else ())))
    if adaptive_noise:
        args += " --adaptive-noise"
    environment = []
    for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        if value := os.environ.get(variable):
            if not Path(value).is_absolute():
                raise ValueError(f"{variable} must be absolute.")
            environment.append(f"Environment={quoted(variable + '=' + value)}")
    extra = "\n".join(environment)
    # The ':' command prefix disables environment-variable substitution in ExecStart.
    return f"""{MARKER}
[Unit]
Description=Ollie local sound alerts
PartOf=graphical-session.target
After=graphical-session-pre.target
StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
Type=exec
ExecStart=:{quoted(str(python))} -u -m ollie listen {args}
{extra}
Restart=on-failure
RestartSec=5s
KillSignal=SIGINT
SuccessExitStatus=130
TimeoutStopSec=10s
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=graphical-session.target
"""


def _managed(path: Path) -> bool:
    if path.is_symlink():
        raise ValueError(f"Refusing to manage a linked unit at {path}.")
    if not path.exists():
        return False
    if not path.is_file() or not path.read_text().startswith(MARKER + "\n"):
        raise ValueError(f"Refusing to replace an unmanaged unit at {path}.")
    return True


def _run(binary: str, *args: str, check: bool = True) -> int:
    executable = shutil.which(binary)
    if executable is None:
        raise RuntimeError(f"{binary} is required for Linux service management.")
    result = subprocess.run([executable, "--user", *args], check=False)
    if check and result.returncode:
        raise RuntimeError(
            f"{binary} failed (exit {result.returncode}). Check your systemd user session."
        )
    return result.returncode


def _install(path: Path, source: str, reduce_noise: bool, adaptive_noise: bool) -> None:
    content = render(source, reduce_noise, adaptive_noise)
    _managed(path)
    # Ensure a working user manager before changing the local unit.
    _run("systemctl", "daemon-reload")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(content)
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    _run("systemctl", "daemon-reload")
    print(f"Installed {path}. Start with ollie service start.")
    print("If already running, use ollie service restart to apply changes.")


def manage(
    action: str, *, source: str = "ai", reduce_noise: bool = False, adaptive_noise: bool = False
) -> int:
    path = unit_path()
    if action == "install":
        _install(path, source, reduce_noise, adaptive_noise)
    elif not _managed(path):
        raise ValueError("No managed service installed. Run ollie service install.")
    elif action == "uninstall":
        _run("systemctl", "disable", "--now", UNIT)
        path.unlink()
        _run("systemctl", "daemon-reload")
        print("Removed Ollie service. Your sound profiles and rules are unchanged.")
    elif action == "logs":
        return _run("journalctl", "--user-unit", UNIT, "--lines=50", "--no-pager", check=False)
    elif action == "status":
        return _run("systemctl", "--no-pager", "status", UNIT, check=False)
    elif action == "disable":
        _run("systemctl", "disable", "--now", UNIT)
    elif action in {"start", "stop", "restart", "enable"}:
        _run("systemctl", action, UNIT)
    else:
        raise ValueError(f"Unknown service action {action!r}.")
    return 0
