from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import audio, cli, profiles
from ollie.detection import HOP, RATE, WINDOW, features, match


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))


def tone(freq=850, offset=0):
    t = np.arange(RATE) / RATE
    signal = np.sin(2 * np.pi * freq * t) * np.exp(-4 * t)
    return np.pad(signal, (offset, RATE - offset))


@pytest.fixture
def known():
    return {
        label: np.stack([features(tone(freq, d)) for d in (0, 1200, 2800)])
        for label, freq in (("bell", 850), ("beep", 2100))
    }


def test_quieter_delayed_bell(known):
    noise = np.random.default_rng(7).normal(0, 0.005, WINDOW)
    name, score = match(tone(850, 6400) * 0.25 + noise, known, 0.85)
    assert name == "bell"
    assert score >= 0.85


def test_second_sound(known):
    assert match(tone(2100, 800), known, 0.85)[0] == "beep"


@pytest.mark.parametrize(
    "clip", [np.zeros(WINDOW), tone(4000), np.random.default_rng(1).normal(0, 0.01, WINDOW)]
)
def test_ignore_unrelated_audio(clip, known):
    assert match(clip, known, 0.85) is None


def test_reject_single_match(known):
    mixed = known["bell"].copy()
    mixed[:2] = known["beep"][:2]
    assert match(tone(), {"mixed": mixed}, 0.85) is None


def test_profiles(known, capsys):
    profiles.save("Front door", known["bell"])
    np.testing.assert_array_equal(profiles.load()["Front door"], known["bell"])
    assert cli.main(["list"]) == 0
    assert capsys.readouterr().out.strip() == "Front door"
    assert (profiles.directory() / "Front door.npy").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("name", ["../test", " ", "a/b", "a" * 49])
def test_invalid_name(name):
    with pytest.raises(ValueError):
        profiles.validate_name(name)


def test_corrupt_profile(known):
    profiles.save("bell", known["bell"])
    np.save(profiles.directory() / "bell.npy", np.zeros(5))
    with pytest.raises(ValueError, match="Invalid profile"):
        profiles.load()


@pytest.mark.parametrize("value", ["0", "1.1", "nan"])
def test_invalid_threshold(value):
    with pytest.raises(SystemExit) as exc:
        cli.main(["listen", "--threshold", value])
    assert exc.value.code == 2


def test_empty_profiles():
    with pytest.raises(SystemExit) as exc:
        cli.main(["listen"])
    assert exc.value.code == 1


def test_learn_and_listen(monkeypatch):
    stream = Mock()
    monkeypatch.setattr(cli, "microphone", lambda: nullcontext(stream))
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(cli, "time", Mock(monotonic=lambda: 100.0))
    alert = Mock()
    monkeypatch.setattr(cli, "notify", alert)
    clips = [np.zeros(WINDOW), tone(), tone(), tone()]
    stream.read.side_effect = [
        item for clip in clips for item in [(np.zeros((HOP, 1)), False), (clip[:, None], False)]
    ]
    assert cli.main(["learn", "doorbell"]) == 0
    stream.read.side_effect = [
        (chunk[:, None], False) for chunk in np.split(tone(), WINDOW // HOP)
    ] + [KeyboardInterrupt()]
    assert cli.main(["listen"]) == 130
    alert.assert_called_once()
    assert alert.call_args.args[0] == "doorbell"


def test_terminal_fallback(monkeypatch, capsys):
    monkeypatch.setattr(audio.shutil, "which", lambda _: None)
    audio.notify("bell", 0.9)
    assert "Detected bell" in capsys.readouterr().out
