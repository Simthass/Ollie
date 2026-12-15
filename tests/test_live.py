import os
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli, live
from ollie.live import PATCH, STRIDE
from ollie.preprocessing import MicrophoneReader


def test_overlapping_windows():
    samples = np.arange(PATCH + 2 * STRIDE, dtype="f")
    stream = Mock()
    stream.read.side_effect = [
        (chunk[:, None], False) for chunk in np.split(samples, [PATCH, PATCH + STRIDE])
    ]
    frames = live.windows(stream)
    for start in (0, STRIDE, 2 * STRIDE):
        np.testing.assert_array_equal(next(frames), samples[start : start + PATCH])
    assert [call.args[0] for call in stream.read.call_args_list] == [PATCH, STRIDE, STRIDE]


def test_dropped_block_restarts_window():
    stream = Mock()
    stream.read.side_effect = [
        (np.zeros((PATCH, 1), "f"), False),
        (np.ones((STRIDE, 1), "f"), True),
        (np.full((PATCH, 1), 0.5, "f"), False),
    ]
    frames = live.windows(stream)
    assert not next(frames).any()
    np.testing.assert_array_equal(next(frames), np.full(PATCH, 0.5))
    stream.read.assert_called_with(PATCH)


@pytest.fixture
def rig(monkeypatch):
    engine = Mock(labels=("Speech", "Doorbell", "Ding-dong", "Knock", "Silence"))
    factory = Mock(return_value=engine)
    stream = Mock()
    microphone = Mock(side_effect=lambda: nullcontext(stream))
    alert = Mock()
    monkeypatch.setattr(live, "Yamnet", factory)
    monkeypatch.setattr(live, "microphone", microphone)
    monkeypatch.setattr(live, "desktop_alert", alert)
    monkeypatch.setattr(
        cli.profiles, "load", Mock(side_effect=AssertionError("profile access"))
    )
    return engine, factory, stream, alert


def run_ai(rig, scores, *flags):
    engine, factory, stream, alert = rig
    engine.infer.side_effect = [(np.array([row], dtype="f"), None) for row in scores]
    sizes = [PATCH] + [STRIDE] * (len(scores) - 1)
    stream.read.side_effect = [(np.zeros((n, 1), "f"), False) for n in sizes] + [
        KeyboardInterrupt()
    ]
    assert cli.main(["listen", "--ai", *flags]) == 130
    factory.assert_called_once()
    assert engine.infer.call_count == len(scores)
    return [call.args[0] for call in alert.call_args_list]


def test_default_targets_and_scores(rig, capsys):
    alerts = run_ai(
        rig,
        [
            [0.95, 0.2, 0.1, 0.2, 0.01],
            [0, 0, 0, 0, 1],
            [0.95, 0.8, 0, 0, 0],
            [0, 0.8, 0, 0, 0],
            [0, 0, 0.9, 0, 0],
            [0, 0, 0.9, 0, 0],
            [0, 0, 0, 0.7, 0],
            [0, 0, 0, 0.7, 0],
        ],
        "--show-scores",
    )
    assert alerts == ["Doorbell", "Ding-dong", "Knock"]
    output = capsys.readouterr().out
    assert "Speech 0.950" in output
    assert "Detected Speech" not in output
    assert "Detected Doorbell • YAMNet score 0.800" in output


def test_replace_targets_and_threshold(rig):
    alerts = run_ai(
        rig,
        [[0.5, 1, 0, 0, 0], [0.75, 0, 0, 0, 0], [0, 0, 0, 0.8, 0], [0, 0, 0, 0.8, 0]],
        "--watch",
        "speech",
        "--watch",
        " KNOCK ",
        "--threshold",
        "0.75",
    )
    assert alerts == ["Speech", "Knock"]


def test_instant_cooldown_expires(rig, monkeypatch):
    clock = Mock()
    clock.monotonic.side_effect = [10.0, 15.9, 16.0]
    monkeypatch.setattr(live, "time", clock)
    assert run_ai(rig, [[0, 0, 0, 0.95, 0]] * 3, "--mode", "instant") == ["Knock", "Knock"]


def test_unknown_class_before_capture(rig, capsys):
    with pytest.raises(SystemExit) as err:
        cli.main(["listen", "--ai", "--watch", "Doorbel"])
    assert err.value.code == 1
    assert "Did you mean Doorbell?" in capsys.readouterr().err
    live.microphone.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        ["--ai", "--threshold", "nan"],
        ["--ai", "--threshold", "0"],
        ["--ai", "--threshold", "1.1"],
        ["--watch", "Knock"],
        ["--show-scores"],
    ],
)
def test_bad_options_do_not_start_model(rig, flags):
    with pytest.raises(SystemExit) as err:
        cli.main(["listen", *flags])
    assert err.value.code == 2
    rig[1].assert_not_called()
    live.microphone.assert_not_called()


def test_missing_model_does_not_open_mic(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(live, "microphone", Mock())
    with pytest.raises(SystemExit) as err:
        cli.main(["listen", "--ai"])
    assert err.value.code == 1
    assert "ollie model install" in capsys.readouterr().err
    live.microphone.assert_not_called()


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_live_real_model_simulated_stereo_input(monkeypatch, capsys):
    source = Mock()
    source.read.side_effect = [(np.zeros((1920, 2), "f"), False)] * 44 + [KeyboardInterrupt()]
    reader = MicrophoneReader(source, 48000, 2)
    monkeypatch.setattr(live, "microphone", lambda: nullcontext(reader))
    monkeypatch.setattr(live, "desktop_alert", Mock())
    assert cli.main(["listen", "--ai", "--show-scores"]) == 130
    assert capsys.readouterr().out.count("Silence 1.000") >= 2
    live.desktop_alert.assert_not_called()


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_live_alignment_matches_offline_model():
    model = live.Yamnet()
    # The offline graph advances 480 ms. Live scoring also checks the midpoint.
    offline_step = 7680
    assert STRIDE * 2 == offline_step
    audio = np.random.default_rng(37).normal(0, 0.04, PATCH + 3 * offline_step).astype("f")
    expected, _ = model.infer(audio)
    actual = np.vstack(
        [
            model.infer(audio[start : start + PATCH])[0]
            for start in range(0, len(audio) - PATCH + 1, STRIDE)
        ]
    )
    assert actual.shape == (7, 521)
    # File inference can append a final partial patch padded with silence.
    # The live stream only emits complete patches.
    np.testing.assert_allclose(actual[::2], expected[:4], atol=1e-5)


def test_saved_rule_controls_live_detection(rig, monkeypatch, capsys):
    from ollie import rules

    engine, *_ = rig
    rules.save(
        {"Speech": rules.Rule(0.7, 10, False), "Knock": rules.Rule(0.4, 1, True, "instant")}
    )
    clock = Mock()
    clock.monotonic.side_effect = [10, 11, 12, 13, 14, 15, 21, 22]
    monkeypatch.setattr(live, "time", clock)
    alerts = run_ai(
        rig,
        [
            [0.6, 0.99, 0, 0, 0],
            [0.9, 0, 0, 0, 0],
            [0.9, 0, 0, 0, 0],
            [0, 0, 0, 0.5, 0],
            [0, 0, 0, 0.5, 0],
            [0.9, 0, 0, 0, 0],
            [0.9, 0, 0, 0, 0],
            [0.9, 0, 0, 0, 0],
        ],
    )
    assert alerts == ["Knock", "Knock"]
    output = capsys.readouterr().out
    assert output.count("Detected Speech") == 2
    assert "Detected Doorbell" not in output
    assert engine.infer.call_count == 8


def test_live_capture_gap_does_not_confirm(rig):
    engine, _, stream, alert = rig
    engine.infer.return_value = (np.array([[0, 0, 0, 0.9, 0]], dtype="f"), None)
    stream.read.side_effect = [
        (np.zeros((PATCH, 1), "f"), False),
        (np.zeros((STRIDE, 1), "f"), True),
        (np.zeros((PATCH, 1), "f"), False),
        KeyboardInterrupt(),
    ]
    assert cli.main(["listen", "--ai"]) == 130
    assert engine.infer.call_count == 2
    alert.assert_not_called()


def test_concurrent_alerts_group_desktop_and_respect_muted_labels(rig, capsys):
    from ollie import rules

    rules.save(
        {"Doorbell": rules.Rule(), "Knock": rules.Rule(), "Speech": rules.Rule(desktop=False)}
    )
    alerts = run_ai(rig, [[0.8, 0.7, 0, 0.9, 0]] * 3)
    assert alerts == ["Knock · Doorbell"]
    output = capsys.readouterr().out
    assert output.count("Detected Speech") == 1
    assert output.count("Detected Knock") == 1
    assert output.count("Detected Doorbell") == 1


def test_limit_one_preserves_previous_winner(rig):
    assert run_ai(rig, [[0, 0.6, 0, 0.9, 0]] * 2, "--max-alerts", "1") == ["Knock"]


def test_denoise_applied_to_each_complete_live_patch(rig, monkeypatch):
    engine, _, _, _ = rig
    filtered = np.full(PATCH, 0.25, dtype="f")
    cleanup = Mock(return_value=filtered)
    monkeypatch.setattr(live, "denoise", cleanup)
    run_ai(rig, [[0, 0.75, 0, 0.95, 0]] * 2, "--denoise")
    assert cleanup.call_count == 2
    assert all(c.args[0] is filtered for c in engine.infer.call_args_list)


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-alerts", "2"],
        ["--denoise"],
        ["--ai", "--max-alerts", "11"],
        ["--ai", "--max-alerts", "0"],
    ],
)
def test_overlap_options_validated_before_listening(rig, flags):
    with pytest.raises(SystemExit) as err:
        cli.main(["listen", *flags])
    assert err.value.code == 2
    live.microphone.assert_not_called()
