import numpy as np
import pytest

from ollie import profiles, training
from ollie.yamnet import EMBEDDING_SIZE


def test_training_saves_only_after_three_examples(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(training, "Yamnet", lambda: object())
    embedding = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
    embedding[0] = 1
    monkeypatch.setattr(training.personal, "example", lambda *a: embedding)
    session = training.Training()
    with pytest.raises(ValueError):
        session.save("Bell")
    session.add(np.array([1]))
    with pytest.raises(ValueError, match="different"):
        session.add(np.array([1]))
    session.add(np.array([2]))
    session.add(np.array([3]))
    session.save("Bell")
    assert profiles.load(personal=True)["Bell"].shape == (3, EMBEDDING_SIZE)
    with pytest.raises(ValueError, match="already exists"):
        session.save("Bell")


def test_quiet_samples_rejected(monkeypatch):
    monkeypatch.setattr(training, "Yamnet", lambda: object())
    monkeypatch.setattr(training.personal, "example", lambda *a: None)
    session = training.Training()
    with pytest.raises(ValueError, match="quiet"):
        session.add(np.zeros(10))
    assert session.count == 0
