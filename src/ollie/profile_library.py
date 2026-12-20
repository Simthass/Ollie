"""Portable feature-only sound profiles, with validated and bounded imports."""

import json
from pathlib import Path

import numpy as np

from . import models, profiles

MAX_BYTES = 512 * 1024


def names(personal: bool) -> list[str]:
    return list(profiles.load(personal=personal))


def rename(old: str, new: str, personal: bool) -> None:
    profiles.validate_name(old)
    profiles.validate_name(new)
    known = profiles.load(personal=personal)
    if old not in known:
        raise ValueError("Unknown profile.")
    if old == new:
        return
    profiles.save(new, known[old], personal=personal, replace=False)
    profiles.forget(old, personal=personal)


def export_profile(name: str, personal: bool) -> dict:
    profiles.validate_name(name)
    known = profiles.load(personal=personal)
    if name not in known:
        raise ValueError("Unknown profile.")
    return {
        "schema": 1,
        "name": name,
        "kind": "personal" if personal else "classic",
        "revision": models.REVISION if personal else None,
        "vectors": known[name].tolist(),
    }


def import_profile(file: Path, *, replace: bool = False) -> str:
    with file.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Profile file exceeds size limit.")
    try:
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "name", "kind", "revision", "vectors"}
            or type(data["schema"]) is not int
            or data["schema"] != 1
        ):
            raise ValueError("Unsupported profile format.")
        name = data["name"]
        if not isinstance(name, str):
            raise ValueError("Invalid profile name.")
        profiles.validate_name(name)
        if data["kind"] not in ("classic", "personal"):
            raise ValueError("Unsupported profile kind.")
        personal = data["kind"] == "personal"
        if data["revision"] != (models.REVISION if personal else None):
            raise ValueError("Incompatible model revision.")
        if not isinstance(data["vectors"], list):
            raise ValueError("Invalid vectors.")
        with np.errstate(over="ignore", invalid="ignore"):
            vectors = np.array(data["vectors"], dtype=np.float32)
        profiles.save(name, vectors, personal=personal, replace=replace)
        return name
    except (TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid profile format.") from exc
