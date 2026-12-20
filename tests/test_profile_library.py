import json

import numpy as np
import pytest

from ollie import profile_library, profiles
from ollie.yamnet import EMBEDDING_SIZE


def test_roundtrip_and_collision(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    vectors = np.zeros((3, EMBEDDING_SIZE), dtype=np.float32)
    vectors[:, 0] = 1
    profiles.save("Bell", vectors, personal=True)
    data = profile_library.export_profile("Bell", True)
    file = tmp_path / "profile.json"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="already exists"):
        profile_library.import_profile(file)
    profile_library.rename("Bell", "Door", True)
    assert profile_library.import_profile(file) == "Bell"
    assert set(profile_library.names(True)) == {"Bell", "Door"}
    data["revision"] = "wrong"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="revision"):
        profile_library.import_profile(file, replace=True)


def test_size_limit(tmp_path):
    file = tmp_path / "large.json"
    file.write_bytes(b"x" * (profile_library.MAX_BYTES + 1))
    with pytest.raises(ValueError, match="size"):
        profile_library.import_profile(file)
