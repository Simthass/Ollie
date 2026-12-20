"""Named snapshots of watch rules, separate from microphone and privacy settings."""

import json
from dataclasses import asdict
from tempfile import NamedTemporaryFile

from . import models, profiles, rules
from .yamnet import load_labels


def directory():
    return rules.path().parent / "presets"


def path(name):
    profiles.validate_name(name)
    return directory() / f"{name}.json"


def names():
    return sorted(file.stem for file in directory().glob("*.json") if file.is_file())


def save(name, *, replace=False):
    target = path(name)
    settings = rules.load(load_labels())
    if not settings:
        raise ValueError("Select at least one watched sound first.")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as stream:
        from pathlib import Path

        temp = Path(stream.name)
        try:
            json.dump(
                {
                    "revision": models.REVISION,
                    "rules": {key: asdict(value) for key, value in settings.items()},
                },
                stream,
                allow_nan=False,
            )
            stream.close()
            if replace:
                temp.replace(target)
            else:
                import os

                try:
                    os.link(temp, target)
                except FileExistsError as exc:
                    raise ValueError("Preset already exists.") from exc
        finally:
            temp.unlink(missing_ok=True)


def use(name):
    target = path(name)
    if target.is_symlink():
        raise ValueError("Refusing linked preset.")
    with target.open("rb") as stream:
        data = json.loads(stream.read(256 * 1024 + 1))
    labels = load_labels()
    if not isinstance(data, dict) or data.get("revision") != models.REVISION:
        raise ValueError("Incompatible preset revision.")
    saved = data.get("rules")
    if not isinstance(saved, dict) or not saved or any(key not in labels for key in saved):
        raise ValueError("Invalid or empty preset.")
    try:
        settings = {key: rules.Rule(**value) for key, value in saved.items()}
    except TypeError as exc:
        raise ValueError("Invalid preset rules.") from exc
    rules.save(settings)


def remove(name):
    path(name).unlink()
