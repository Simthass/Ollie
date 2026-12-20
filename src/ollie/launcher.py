"""Opt-in, per-user desktop launcher and control-panel autostart integration."""

import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

MARKER = "# Managed by Ollie desktop launcher."


def path(autostart: bool = False) -> Path:
    if autostart:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        directory = "autostart"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
        directory = "applications"
    if not base.is_absolute():
        raise ValueError("XDG base directory must be absolute.")
    return base / directory / "ollie.desktop"


def exec_arg(value: str) -> str:
    """Escape desktop-entry Exec syntax and the desktop string value layer."""
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Launcher paths must not contain control characters.")
    # Exec field codes are expanded even in a quoted argument.
    value = value.replace("%", "%%")
    value = "".join("\\" + char if char in '\\"$`' else char for char in value)
    return '"' + value.replace("\\", "\\\\") + '"'


def render(autostart: bool = False) -> str:
    python = exec_arg(str(Path(sys.executable).absolute()))
    args = " --tray" if autostart else ""
    return f"""{MARKER}
[Desktop Entry]
Type=Application
Name=Ollie
Comment=Local sound alerts and listener controls
Exec={python} -m ollie desktop{args}
Icon=audio-input-microphone
Terminal=false
Categories=Utility;
StartupNotify=false
"""


def managed(file: Path) -> bool:
    if file.is_symlink():
        raise ValueError(f"Refusing to manage linked launcher: {file}")
    if not file.exists():
        return False
    if not file.is_file() or not file.read_text().startswith(MARKER + "\n"):
        raise ValueError(f"Refusing to change unmanaged launcher: {file}")
    return True


def manage(action: str, *, autostart: bool = False) -> None:
    file = path(autostart)
    installed = managed(file)
    if action == "status":
        print(f"{'Installed' if installed else 'Not installed'}: {file}")
    elif action == "remove":
        if installed:
            file.unlink()
        print(f"Removed launcher if installed: {file}")
    elif action == "install":
        content = render(autostart)
        file.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=file.parent, delete=False) as f:
            temp = Path(f.name)
            try:
                f.write(content)
                f.close()
                temp.replace(file)
            finally:
                temp.unlink(missing_ok=True)
        print(f"Installed launcher: {file}")
    else:
        raise ValueError("Unknown launcher action.")
