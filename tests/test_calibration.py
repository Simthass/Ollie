import numpy as np
import pytest

from ollie import calibration
from ollie.yamnet import PATCH


def test_threshold_sweep_reuses_inference(monkeypatch, tmp_path):
    from types import SimpleNamespace

    positive = tmp_path / "positive" / "a.wav"
    negative = tmp_path / "negative" / "b.wav"
    for path in (positive, negative):
        path.parent.mkdir()
        path.touch()
    monkeypatch.setattr(calibration, "Yamnet", lambda: SimpleNamespace(labels=["Knock"]))
    monkeypatch.setattr(
        calibration,
        "read_clip",
        lambda path: np.full(PATCH, 0.8 if path == positive else 0.4, dtype=np.float32),
    )
    calls = []

    def score(engine, patch, **kw):
        calls.append(patch[0])
        return np.array([patch[0]])

    monkeypatch.setattr(calibration, "score_window", score)
    result = calibration.sweep("Knock", tmp_path, [0.3, 0.5, 0.9], mode="instant")
    assert len(calls) == 2
    assert result["best_threshold"] == 0.5
    assert result["candidates"][1]["f1"] == 1
    assert result["candidates"][0]["false_positive_rate"] == 1
    assert result["candidates"][2]["recall"] == 0


def test_invalid_threshold_before_model(tmp_path):
    with pytest.raises(ValueError):
        calibration.sweep("Knock", tmp_path, [float("nan")])
