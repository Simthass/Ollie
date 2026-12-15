import os
import wave
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli, live, models, personal, profiles, rules
from ollie.detection import HOP, PROFILE_SHAPE, RATE, WINDOW
from ollie.yamnet import EMBEDDING_SIZE, PATCH, STRIDE


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "directory", lambda: tmp_path / "profiles")


def vector(index=0):
    result = np.zeros(EMBEDDING_SIZE, dtype="f")
    result[index] = 1
    return result


def tone(n=WINDOW, hz=520):
    return (0.2 * np.sin(np.arange(n) * (2 * np.pi * hz / RATE))).astype("f")


def save(name="Bell", index=0):
    personal.save(name, np.stack([vector(index)] * 3))


def test_separate_private_storage_and_forget(capsys, monkeypatch):
    legacy = np.eye(*PROFILE_SHAPE, dtype="f")
    profiles.save("Bell", legacy)
    save()
    save("Keys", 1)
    files = list(profiles.directory().rglob("*.*"))
    assert len(files) == 3
    assert all(p.suffix == ".npy" and p.stat().st_mode & 0o077 == 0 for p in files)
    assert cli.main(["list", "--personal"]) == 0
    assert capsys.readouterr().out.splitlines() == ["Bell", "Keys"]
    assert cli.main(["forget", "Bell", "--personal"]) == 0
    assert list(profiles.load(personal=True)) == ["Keys"]
    np.testing.assert_array_equal(profiles.load()["Bell"], legacy)
    with pytest.raises(ValueError):
        profiles.forget("../Bell", personal=True)
    monkeypatch.setattr(models, "REVISION", "different")
    assert not profiles.load(personal=True)


@pytest.mark.parametrize("invalid", [b"", b"bad data", np.eye(*PROFILE_SHAPE), np.nan])
def test_corrupt_profile_rejected(invalid):
    save()
    path = next(profiles.directory().rglob("*.npy"))
    if isinstance(invalid, bytes):
        path.write_bytes(invalid)
    else:
        np.save(path, invalid)
    with pytest.raises(ValueError, match="Invalid profile for Bell"):
        personal.Matcher()


def test_disagreement_preserves_previous_profile():
    save()
    with pytest.raises(ValueError, match="different"):
        personal.save("Bell", np.stack([vector(2), vector(2), vector(1)]))
    np.testing.assert_array_equal(profiles.load(personal=True)["Bell"], [vector()] * 3)


def test_median_and_quiet_gate():
    personal.save("Bell", np.stack([vector(), vector(), 0.6 * vector() + 0.8 * vector(1)]))
    save("Keys", 1)
    matcher = personal.Matcher()
    np.testing.assert_allclose(matcher.scores(tone(), 8 * vector(1)), [0, 1])
    np.testing.assert_allclose(matcher.scores(tone(), vector()), [1, 0])
    assert not matcher.scores(tone() * 0.001, vector()).any()
    assert not matcher.scores(tone(), vector() * 0).any()


def test_capture_retries_and_embeds_only_loudest_patch(monkeypatch):
    stream = Mock()
    clips = [(tone(), True), (np.zeros(WINDOW), False)] + [
        (np.pad(tone(PATCH), (WINDOW - PATCH, 0)), False)
    ] * 3
    stream.read.side_effect = [
        item
        for clip, overflow in clips
        for item in [(np.zeros((HOP, 1)), False), (clip[:, None], overflow)]
    ]
    monkeypatch.setattr(cli, "microphone", lambda: nullcontext(stream))
    monkeypatch.setattr("builtins.input", lambda _: "")
    engine = Mock()
    engine.infer.return_value = None, 3 * vector()[None, :]
    monkeypatch.setattr(cli, "Yamnet", lambda: engine)
    assert cli.main(["learn", "Bell", "--personal"]) == 0
    assert engine.infer.call_count == 3
    np.testing.assert_array_equal(engine.infer.call_args.args[0], tone(PATCH))
    np.testing.assert_array_equal(profiles.load(personal=True)["Bell"], [vector()] * 3)


def test_offline_short_clip_and_last_window(monkeypatch, capsys):
    save()
    save("Keys", 1)
    short = next(personal.patches(tone(10)))
    assert len(short) == PATCH and not short[10:].any()
    engine = Mock()
    engine.infer.side_effect = [(None, vector(i)[None, :]) for i in (2, 2, 1)]
    monkeypatch.setattr(cli, "Yamnet", lambda: engine)
    monkeypatch.setattr(cli, "read_clip", lambda _: tone(PATCH + STRIDE + 1))
    assert cli.main(["classify", "new.wav", "--personal", "--top", "1"]) == 0
    assert capsys.readouterr().out.strip() == "1.0000  Keys"


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], "Personal · Knock"),
        (["--ai"], "Knock · Personal · Knock"),
        (["--ai", "--similarity", "0.95"], "Knock"),
        (["--ai", "--max-alerts", "1"], "Knock"),
    ],
)
def test_live_combined_reuses_one_inference(flags, expected, monkeypatch, capsys):
    save("Knock")
    rules.save({"Knock": rules.Rule()})
    stream = Mock()
    stream.read.side_effect = [(tone(n)[:, None], False) for n in (PATCH, STRIDE)] + [
        KeyboardInterrupt()
    ]
    engine = Mock(labels=("Knock",))
    embedding = 0.8 * vector() + 0.6 * vector(1)
    engine.infer.return_value = np.array([[0.9]]), embedding[None, :]
    monkeypatch.setattr(live, "microphone", lambda: nullcontext(stream))
    monkeypatch.setattr(live, "Yamnet", lambda: engine)
    monkeypatch.setattr(live, "desktop_alert", Mock())
    assert cli.main(["listen", "--personal", "--show-scores", *flags]) == 130
    assert engine.infer.call_count == 2
    live.desktop_alert.assert_called_once_with(expected)
    output = capsys.readouterr().out
    assert ("similarity 0.800" in output) == ("Personal" in expected)


@pytest.mark.parametrize(
    "args,code",
    [
        (["listen", "--personal"], 1),
        (["listen", "--personal", "--threshold", "0.5"], 2),
        (["listen", "--personal", "--watch", "Knock"], 2),
        (["listen", "--personal", "--similarity", "nan"], 2),
        (["listen", "--personal", "--similarity", "0"], 2),
        (["listen", "--ai", "--similarity", "0.8"], 2),
        (["learn", "Bell", "--files", "a", "b", "c"], 2),
        (["learn", "Bell", "--personal", "--files", "a", "b", "./a"], 1),
    ],
)
def test_invalid_requests_before_model_or_capture(args, code, monkeypatch):
    factory = Mock(side_effect=AssertionError("unexpected model or microphone"))
    for module in (cli, live):
        monkeypatch.setattr(module, "Yamnet", factory)
        monkeypatch.setattr(module, "microphone", factory)
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == code


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_real_yamnet_learn_wavs_and_compare_unseen_audio(tmp_path, capsys):
    def wav(name, signal):
        path = tmp_path / f"{name}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", ""))
            out.writeframes((signal * 32767).astype("<i2").tobytes())
        return str(path)

    def chime(delay):
        bell = tone(RATE) + 0.3 * tone(RATE, 1040)
        return np.pad(bell * np.exp(-np.arange(RATE) / 6000), (delay, RATE - delay))

    files = [wav(str(i), chime(i * 600)) for i in range(3)]
    assert cli.main(["learn", "Bell", "--personal", "--files", *files]) == 0
    capsys.readouterr()
    for name, signal, match in [
        ("held-out", 0.75 * chime(2000), True),
        ("noise", np.random.default_rng(7).normal(0, 0.08, WINDOW), False),
        ("silent", np.zeros(WINDOW), False),
    ]:
        assert cli.main(["classify", wav(name, signal), "--personal"]) == 0
        score = float(capsys.readouterr().out.split()[0])
        assert (score >= personal.SIMILARITY) == match
