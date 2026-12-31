"""Check the built wheel and its installed CLI without accessing user state or audio."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def verify(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        expected = {
            "ollie/cli.py",
            "ollie/live.py",
            "ollie/desktop_ui.py",
            "ollie/status_bar.py",
            "ollie/calibration.py",
            "ollie/feedback.py",
            "ollie/alert_budget.py",
        }
        if not expected <= names:
            raise ValueError(f"Wheel lacks required modules: {expected - names}")
        metadata = next(name for name in names if name.endswith(".dist-info/METADATA"))
        version = re.search(r"^Version: (.+)$", archive.read(metadata).decode(), re.MULTILINE)
        if version is None:
            raise ValueError("Wheel metadata missing version.")
    with tempfile.TemporaryDirectory() as folder:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for variable in (
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
            "XDG_RUNTIME_DIR",
            "XDG_CACHE_HOME",
        ):
            env[variable] = str(Path(folder) / variable)

        def run(*args):
            return subprocess.check_output(
                [sys.executable, "-I", "-m", "ollie", *args],
                cwd=folder,
                env=env,
                text=True,
                timeout=15,
            )

        if run("--version").strip() != f"Ollie {version.group(1)}":
            raise ValueError("Installed version differs from wheel metadata.")
        status = json.loads(run("status-bar"))
        if status["alt"] != "unavailable":
            raise ValueError("Unexpected listener state in isolated smoke test.")
        if json.loads(run("feedback", "list")) != []:
            raise ValueError("Unexpected history in isolated smoke test.")
        if Path(env["XDG_STATE_HOME"]).exists():
            raise ValueError("Read-only commands unexpectedly wrote state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    verify(args.wheel)
    print("Wheel and isolated CLI smoke checks passed.")
