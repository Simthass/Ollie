import wave
from unittest.mock import Mock

import numpy as np
import pytest
import soxr

from ollie.audio import _input_format
from ollie.preprocessing import RATE, MicrophoneReader, read_clip


def write_clip(path, raw, rate=RATE, width=2, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(raw)
    return path


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm_scaling(tmp_path, width):
    scale = 1 << (8 * width - 1)
    samples = [-scale, -scale // 2, -1, 0, 1, scale // 2, scale - 1]
    raw = b"".join(
        (sample + (128 if width == 1 else 0)).to_bytes(width, "little", signed=width > 1)
        for sample in samples
    )
    audio = read_clip(write_clip(tmp_path / "sound.wav", raw, width=width))
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, (np.array(samples) / scale).astype("f"))


def test_mono_mix_preserves_levels(tmp_path):
    raw = np.array([[100, -100], [2, 0], [-32768, -32768]], dtype="<i2").tobytes()
    audio = read_clip(write_clip(tmp_path / "stereo.wav", raw, channels=2))
    np.testing.assert_array_equal(audio, [0, 1 / 32768, -1])


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000, 192000])
def test_tone_duration_and_pitch(tmp_path, rate):
    t = np.arange(rate) / rate
    tone = (np.sin(2 * np.pi * 800 * t) * 16384).astype("<i2")
    audio = read_clip(write_clip(tmp_path / "tone.wav", tone.tobytes(), rate))
    assert audio.shape == (RATE,)
    assert audio.dtype == np.float32
    assert np.argmax(abs(np.fft.rfft(audio))) == 800
    assert np.std(audio) == pytest.approx(0.5 / np.sqrt(2), abs=0.001)


def test_above_nyquist_does_not_alias(tmp_path):
    t = np.arange(48000) / 48000
    raw = (np.sin(2 * np.pi * 12000 * t) * 30000).astype("<i2").tobytes()
    out = read_clip(write_clip(tmp_path / "high.wav", raw, 48000))
    assert np.max(abs(out[500:-500])) < 0.001


def test_clamps_filter_overshoot(tmp_path):
    raw = np.repeat([-32768, 32767], 2400).astype("<i2").tobytes()
    out = read_clip(write_clip(tmp_path / "step.wav", raw, 48000))
    assert out.max() == 1 and out.min() == -1


@pytest.mark.parametrize("frames", [0, 8000 * 30 + 1])
def test_reject_invalid_length(tmp_path, frames):
    with pytest.raises(ValueError, match="30 seconds"):
        read_clip(write_clip(tmp_path / "length.wav", bytes(frames * 2), 8000))


def test_maximum_duration(tmp_path):
    audio = read_clip(write_clip(tmp_path / "full.wav", bytes(44100 * 30 * 2), 44100))
    assert audio.size == 30 * RATE and not audio.any()


def test_truncated(tmp_path):
    path = write_clip(tmp_path / "broken.wav", bytes(20))
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="Truncated"):
        read_clip(path)


def test_channel_limit(tmp_path):
    with pytest.raises(ValueError, match="mono or stereo"):
        read_clip(write_clip(tmp_path / "surround.wav", bytes(24), channels=6))


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_stream_matches_whole_file_across_reads(rate):
    samples = np.random.default_rng(11).uniform(-0.4, 0.4, (rate * 4, 2)).astype("f")
    offset = 0

    def read(count):
        nonlocal offset
        offset += count
        assert offset <= len(samples)
        return samples[offset - count : offset], False

    stream = Mock(read=read)
    reader = MicrophoneReader(stream, rate, 2)
    blocks = []
    for length in [3200, 32000, 113, 3200, 3199, 512]:
        block, overflow = reader.read(length)
        assert not overflow and block.shape == (length, 1)
        blocks.append(block[:, 0])
    combined = np.concatenate(blocks)
    ref = samples.mean(axis=1)
    if rate != RATE:
        ref = soxr.resample(ref, rate, RATE, quality="HQ")
    np.testing.assert_allclose(combined, ref[: len(combined)], atol=1e-5)


def test_overflow_resets_pending_samples_and_filter():
    stream = Mock()
    stream.read.side_effect = lambda n: (np.ones((n, 1), "f") * 0.5, False)
    reader = MicrophoneReader(stream, 48000, 1)
    reader.read(100)
    stream.read.side_effect = [(np.zeros((1920, 1), "f"), i == 0) for i in range(20)]
    block, dropped = reader.read(3200)
    assert dropped and not block.any()
    _, dropped = reader.read(3200)
    assert not dropped


def test_repeated_overflow_is_bounded():
    stream = Mock()
    stream.read.side_effect = lambda n: (np.zeros((n, 1), "f"), True)
    with pytest.raises(RuntimeError, match="overflows"):
        MicrophoneReader(stream, 48000, 1).read(3200)


def test_invalid_input():
    stream = Mock()
    stream.read.return_value = np.array([[np.nan]], dtype="f"), False
    with pytest.raises(ValueError, match="non-finite"):
        MicrophoneReader(stream, RATE, 1).read(1)


def test_native_microphone_fallback():
    sd = Mock(PortAudioError=RuntimeError)
    sd.query_devices.return_value = {"default_samplerate": 48000.0, "max_input_channels": 2}
    sd.check_input_settings.side_effect = [RuntimeError(), RuntimeError(), None]
    assert _input_format(sd) == (48000, 2)
    assert sd.check_input_settings.call_args.kwargs == {
        "samplerate": 48000,
        "channels": 2,
        "dtype": "float32",
    }


def test_supported_microphone_uses_direct_capture():
    sd = Mock()
    assert _input_format(sd) == (16000, 1)
    sd.query_devices.assert_not_called()
