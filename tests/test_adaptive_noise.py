import numpy as np

from ollie.noise import AdaptiveNoise
from ollie.service import render


def test_adaptive_stationary_tone_and_reset():
    tone = (0.08 * np.sin(np.arange(16000) * 2 * np.pi * 500 / 16000)).astype("f")
    adaptive = AdaptiveNoise()
    for _ in range(4):
        np.testing.assert_array_equal(adaptive.process(tone), tone)
    result = adaptive.process(tone)
    assert result.shape == tone.shape
    assert np.std(result) < np.std(tone)
    assert np.isfinite(result).all()
    adaptive.reset()
    np.testing.assert_array_equal(adaptive.process(tone), tone)


def test_quiet_windows_unchanged_and_bounded_state():
    adaptive = AdaptiveNoise()
    signal = np.full(100, 0.001, dtype="f")
    for _ in range(40):
        np.testing.assert_array_equal(adaptive.process(signal), signal)
    assert len(adaptive.levels) == 25


def test_service_adaptive_option():
    assert "--adaptive-noise" in render("ai", False, True)
