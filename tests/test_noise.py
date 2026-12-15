import os
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli
from ollie.live import PATCH
from ollie.noise import denoise
from ollie.preprocessing import RATE
from ollie.yamnet import Yamnet


@pytest.mark.parametrize("length", [1, 1920, 2048, 2051, PATCH, RATE * 30])
def test_length_and_range(length):
    audio = np.random.default_rng(23).uniform(-1, 1, length).astype("f")
    before = audio.copy()
    result = denoise(audio)
    assert result.shape == (length,)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert abs(result).max() <= 1
    np.testing.assert_array_equal(audio, before)


@pytest.mark.parametrize(
    "invalid", [np.array([np.inf]), np.array([np.nan]), np.zeros((5, 2)), np.array([123])]
)
def test_reject_invalid_audio(invalid):
    with pytest.raises(ValueError, match="finite mono"):
        denoise(invalid)


def test_silence_and_short_clips_unchanged():
    for audio in [np.zeros(PATCH, "f"), np.array([0.1, -0.1], "f")]:
        np.testing.assert_array_equal(denoise(audio), audio)


def test_suppresses_tonal_hum_while_retaining_short_chime():
    t = np.arange(PATCH) / RATE
    hum = 0.12 * np.sin(2 * np.pi * 125 * t)
    chime = 0.5 * np.sin(2 * np.pi * 1500 * t) * ((t > 0.4) & (t < 0.45))
    result = denoise((hum + chime).astype("f"))
    assert np.std(result[512:5000]) < 0.2 * np.std(hum)
    assert np.std(result - chime) < 0.4 * np.std(hum)
    # No mixing history between successive inference windows.
    assert not denoise(np.zeros(PATCH, "f")).any()


def test_impulse_timing_survives_overlap_add():
    source = np.zeros(PATCH, "f")
    source[[0, 512, 10002, -1]] = [0.5, 0.3, -0.4, 0.2]
    np.testing.assert_allclose(denoise(source), source, atol=1e-6)


@pytest.mark.parametrize("enabled", [True, False])
def test_file_classification_is_opt_in(enabled, monkeypatch):
    signal = np.sin(2 * np.pi * 125 * np.arange(PATCH) / RATE).astype("f")
    monkeypatch.setattr(cli, "read_clip", lambda _: signal)
    engine = Mock()
    engine.classify.return_value = []
    monkeypatch.setattr(cli, "Yamnet", lambda: engine)
    args = ["classify", "sample.wav"]
    if enabled:
        args.append("--denoise")
    assert cli.main(args) == 0
    np.testing.assert_array_equal(
        engine.classify.call_args.args[0], denoise(signal) if enabled else signal
    )


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_real_model_accepts_filtered_audio():
    t = np.arange(PATCH) / RATE
    signal = 0.15 * np.sin(2 * np.pi * 120 * t) + 0.35 * np.sin(2 * np.pi * 800 * t) * (
        t < 0.25
    )
    scores, embedding = Yamnet().infer(denoise(signal))
    assert scores.shape == (1, 521)
    assert embedding.shape == (1, 1024)
