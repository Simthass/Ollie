import json
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli, devices, history, monitor


def test_meter_dbfs_math_and_aggregate():
    meter = monitor.Meter()
    first = meter.observe(np.array([0.5, -0.5]), False, 200)
    assert first["rms_dbfs"] == pytest.approx(-6.0206)
    assert first["peak_dbfs"] == pytest.approx(-6.0206)
    assert first["status"] == "signal"
    second = meter.observe(np.array([0.0, 1.0]), False, 180)
    assert second["rms_dbfs"] == pytest.approx(-3.0103)
    assert second["near_clip_fraction"] == 0.5
    assert second["status"] == "near clipping"
    gap = meter.observe(np.array([1.0, 1.0]), True, 220)
    assert gap["status"] == "dropped"
    assert gap["peak_dbfs"] is None
    result = meter.summary(interrupted=False)
    assert result["rms_dbfs"] == pytest.approx(20 * np.log10(np.sqrt(1.5 / 4)))
    assert result["peak_dbfs"] == 0
    assert result["near_clip_fraction"] == 0.25
    assert result["dropped_blocks"] == 1
    assert result["mean_read_ms"] == 200
    assert result["max_read_ms"] == 220


def test_silence_is_valid_json():
    meter = monitor.Meter()
    row = meter.observe(np.zeros(3200), False, 1)
    assert row["status"] == "quiet"
    assert row["rms_dbfs"] is None
    assert row["peak_dbfs"] is None
    assert meter.summary(interrupted=False)["valid_audio_seconds"] == 0.2
    assert json.loads(json.dumps(row, allow_nan=False))["rms_dbfs"] is None


@pytest.mark.parametrize("invalid", [np.array([]), np.array([np.nan]), np.array([1.1])])
def test_invalid_samples(invalid):
    with pytest.raises(ValueError):
        monitor.Meter().observe(invalid, False, 1)


def test_monitor_ndjson_and_no_preferences(monkeypatch, capsys):
    stream = Mock()
    stream.read.side_effect = [(np.full((monitor.BLOCK, 1), 0.25), n == 3) for n in range(5)]
    mic = Mock(return_value=nullcontext(stream))
    monkeypatch.setattr(monitor, "microphone", mic)
    assert cli.main(["monitor", "--seconds", "1", "--device", "2", "--json"]) == 0
    mic.assert_called_once_with(2, announce=False)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 6
    assert rows[3]["dropped"]
    assert rows[-1]["type"] == "summary"
    assert rows[-1]["valid_audio_seconds"] == 0.8
    assert not history.path().exists()
    assert not devices.path().exists()


def test_monitor_ctrl_c_summarizes_and_closes(monkeypatch, capsys):
    stream = Mock()
    stream.read.side_effect = [(np.zeros((monitor.BLOCK, 1)), False), KeyboardInterrupt()]
    capture = Mock()
    capture.__enter__ = Mock(return_value=stream)
    capture.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(monitor, "microphone", lambda *_args, **_kw: capture)
    assert cli.main(["monitor", "--json"]) == 130
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[-1]["interrupted"]
    capture.__exit__.assert_called_once()


def test_all_dropped_returns_failure(monkeypatch, capsys):
    stream = Mock()
    stream.read.return_value = (np.zeros((monitor.BLOCK, 1)), True)
    monkeypatch.setattr(monitor, "microphone", lambda *_args, **_kw: nullcontext(stream))
    assert cli.main(["monitor", "--seconds", "1", "--json"]) == 1
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["valid_audio_seconds"] == 0
    assert summary["dropped_blocks"] == 5


@pytest.mark.parametrize("duration", ["0", "-1", "3601"])
def test_invalid_duration_before_capture(monkeypatch, duration):
    mic = Mock()
    monkeypatch.setattr(monitor, "microphone", mic)
    with pytest.raises(SystemExit):
        cli.main(["monitor", "--seconds", duration])
    mic.assert_not_called()
