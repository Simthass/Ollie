import json
import os
import wave
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli, evaluation, live, personal, rules
from ollie.preprocessing import RATE
from ollie.yamnet import PATCH, STRIDE, Yamnet


def write(path, level, length=PATCH + STRIDE):
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes(np.full(length, level, dtype="<i2").tobytes())


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    write(tmp_path / "positive/hit.WAV", 1)
    write(tmp_path / "negative/quiet.wav", 2)
    engine = Mock(labels=("Dog", "Knock"))
    monkeypatch.setattr(evaluation, "Yamnet", lambda: engine)
    fail = Mock(side_effect=AssertionError("no microphone or pop-up during replay"))
    monkeypatch.setattr(live, "microphone", fail)
    monkeypatch.setattr(live, "desktop_alert", fail)
    return tmp_path, engine


def frames(scores):
    return [(np.array([[1, s]], dtype="f"), None) for s in scores]


def test_confusion_matrix_and_errors(dataset, capsys):
    root, engine = dataset
    write(root / "positive/missed.wav", 3)
    write(root / "negative/false.wav", 4)
    engine.infer.side_effect = frames([0.7, 0.7, 0, 0.7, 0.7, 0.7, 0.7, 0])
    assert cli.main(["evaluate", "knock", str(root), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["target"] == "Knock"
    assert result["clips"] == 4
    assert all(result[k] == 1 for k in ("tp", "fp", "fn", "tn"))
    assert all(
        result[k] == 0.5
        for k in ("accuracy", "precision", "recall", "f1", "false_positive_rate")
    )
    assert result["missed"] == ["missed.wav"]
    assert result["false_alerts"] == ["false.wav"]


def test_no_confirmation_across_files(dataset, capsys):
    root, engine = dataset
    engine.infer.side_effect = frames([0, 0.9, 0.9, 0])
    assert cli.main(["evaluate", "Knock", str(root)]) == 0
    output = capsys.readouterr().out
    assert "N/A" in output
    assert "TP 0  FP 0  FN 1  TN 1" in output
    assert "hit.WAV" in output


def test_rule_override_and_one_vote_per_file(dataset, monkeypatch):
    root, engine = dataset
    rules.save({"Knock": rules.Rule(0.7, mode="instant")})
    cleanup = Mock(side_effect=lambda x: x)
    monkeypatch.setattr(live, "denoise", cleanup)
    engine.infer.side_effect = frames([0.6, 0.8, 0.6, 0.6])
    result = evaluation.evaluate("Knock", root, reduce_noise=True)
    assert result["accuracy"] == 1
    assert cleanup.call_count == 4
    engine.infer.side_effect = frames([0.6, 0.6])
    assert evaluation.evaluate("Knock", root, threshold=0.5)["fp"] == 1
    assert rules.load(engine.labels)["Knock"].threshold == 0.7


def test_personal_replay(dataset, monkeypatch, capsys):
    root, engine = dataset
    engine.infer.return_value = np.zeros((1, 2)), np.ones((1, 1024))
    matcher = Mock(names=("Another", "Knock"))
    matcher.scores.side_effect = [np.array([1, s]) for s in (0.9, 0.9, 0.8, 0.8)]
    monkeypatch.setattr(personal, "Matcher", lambda: matcher)
    assert (
        cli.main(["evaluate", "Knock", str(root), "--personal", "--similarity", ".9", "--json"])
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["personal"] and result["accuracy"] == 1
    assert result["threshold"] == 0.9


@pytest.mark.parametrize(
    "flags",
    [
        ["--personal", "--threshold", ".5"],
        ["--similarity", ".5"],
        ["--threshold", "nan"],
        ["--personal"],
        ["--threshold", "0"],
    ],
)
def test_invalid_flags(dataset, flags, monkeypatch):
    root, engine = dataset
    monkeypatch.setattr(personal, "Matcher", lambda: Mock(names=("Other",)))
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "Knock", str(root), *flags])
    assert error.value.code == 1
    engine.infer.assert_not_called()


def test_dataset_validation(dataset):
    root, engine = dataset
    with pytest.raises(ValueError, match="one sound"):
        evaluation.evaluate("@doors", root)
    with pytest.raises(ValueError, match="positive"):
        evaluation.evaluate("Knock", root / "unknown")
    write(root / "positive/hit.WAV", 1, PATCH)
    with pytest.raises(ValueError, match="1.215"):
        evaluation.evaluate("Knock", root)
    engine.infer.return_value = frames([0])[0]
    write(root / "positive/hit.WAV", 2)
    with pytest.raises(ValueError, match="Duplicate audio"):
        evaluation.evaluate("Knock", root)
    (root / "positive/hit.WAV").write_bytes(b"bad")
    with pytest.raises(ValueError, match="hit.WAV"):
        evaluation.evaluate("Knock", root)


def test_benchmark_cadence_and_warmup(monkeypatch, capsys):
    clock = Mock()
    clock.now = 0.0
    clock.perf_counter.side_effect = lambda: clock.now
    clock.process_time.side_effect = [1.0, 1.025]

    def advance(seconds):
        clock.now += seconds

    clock.sleep.side_effect = advance
    delays = iter([0.001] * 3 + [0.003] * 4 + [0.250])
    engine = Mock()
    engine.infer.side_effect = lambda patch: advance(next(delays))
    monkeypatch.setattr(evaluation, "Yamnet", lambda: engine)
    monkeypatch.setattr(evaluation, "time", clock)
    assert cli.main(["benchmark", "--windows", "5", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["median_ms"] == pytest.approx(3)
    assert report["cpu_ms_per_window"] == pytest.approx(5)
    assert report["over_budget"] == 1
    assert report["p95_ms"] > 190
    assert engine.infer.call_count == 8
    assert all(c.args[0].shape == (PATCH,) for c in engine.infer.call_args_list)
    assert clock.now == pytest.approx(0.003 + 0.24 + 0.24 * 4 + 0.25)


@pytest.mark.parametrize("n", [4, 251])
def test_benchmark_limits(n):
    with pytest.raises(ValueError):
        evaluation.benchmark(n)


@pytest.mark.parametrize(
    "size", [10, PATCH, PATCH + 1, PATCH + STRIDE, PATCH + 20 * STRIDE + 7, RATE * 30]
)
def test_file_batch_coverage(size):
    samples = np.arange(size, dtype="f")
    engine = Mock()

    def infer(audio):
        assert len(audio) <= PATCH + 18 * STRIDE
        n = (len(audio) - PATCH) // (2 * STRIDE) + 1
        return None, np.arange(n + 1)

    engine.infer.side_effect = infer
    expected = list(personal.patches(samples))
    actual = list(personal._file_embeddings(engine, samples))
    assert sorted(x[0] for x in expected) == sorted(x[0] for x, _ in actual)
    if size > PATCH + 10 * STRIDE:
        assert engine.infer.call_count < len(expected) / 2


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_batched_embeddings_match_individual_windows():
    engine = Yamnet()
    samples = np.random.default_rng(11).normal(0, 0.05, PATCH + 23 * STRIDE + 107).astype("f")
    for patch, embedding in personal._file_embeddings(engine, samples):
        np.testing.assert_allclose(embedding, engine.infer(patch)[1][0], atol=1e-5)
