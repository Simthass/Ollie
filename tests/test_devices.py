import json
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import audio, cli, devices, live
from ollie.preprocessing import RATE
from ollie.yamnet import PATCH


def info(name, channels, host=0, rate=48000):
    return {
        "name": name,
        "max_input_channels": channels,
        "hostapi": host,
        "default_samplerate": rate,
    }


@pytest.fixture
def backend(monkeypatch, tmp_path):
    sd = Mock(PortAudioError=RuntimeError)
    building = [
        info("Speakers", 0),
        info("Internal microphone", 2),
        info("USB microphone", 1, 1, 44100),
    ]
    sd.query_devices.side_effect = lambda device=None, kind=None: (
        building if device is None and kind is None else building[device]
    )
    sd.query_hostapis.return_value = [{"name": "ALSA"}, {"name": "USB host"}]
    sd.default.device = (1, 0)
    monkeypatch.setattr(devices, "backend", lambda: sd)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return sd, building


def test_discovery_without_capture(backend, capsys):
    sd, _ = backend
    assert cli.main(["devices", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["index"] for row in rows] == [1, 2]
    assert rows[0]["default"]
    assert rows[1]["rate"] == 44100
    assert rows[1]["host_api"] == "USB host"
    sd.InputStream.assert_not_called()
    assert not devices.path().exists()


def test_save_reorder_override_and_reset(backend, capsys):
    sd, records = backend
    assert cli.main(["devices", "use", "2"]) == 0
    assert devices.path().stat().st_mode & 0o077 == 0
    assert json.loads(devices.path().read_text()) == {
        "name": "USB microphone",
        "host_api": "USB host",
    }
    records.insert(0, info("Different device", 1))
    sd.default.device = (2, 1)
    current = devices.inputs(sd)
    assert devices.select(current).index == 3
    assert devices.select(current, "default").index == 2
    assert devices.select(current, 0).name == "Different device"
    assert cli.main(["devices", "status"]) == 0
    assert "Input 3: USB microphone" in capsys.readouterr().out
    assert cli.main(["devices", "reset"]) == 0
    assert devices.select(current).index == 2
    assert not devices.path().exists()
    sd.InputStream.assert_not_called()


def test_missing_or_ambiguous_saved_device_never_falls_back(backend):
    sd, records = backend
    cli.main(["devices", "use", "2"])
    records.pop()
    with pytest.raises(ValueError, match="unavailable"):
        with audio.microphone():
            pytest.fail("captured the wrong microphone")
    sd.InputStream.assert_not_called()
    records.extend([info("USB microphone", 1, 1)] * 2)
    with pytest.raises(ValueError, match="ambiguous"):
        devices.select(devices.inputs(sd))
    old = devices.path().read_bytes()
    with pytest.raises(ValueError, match="Multiple inputs"):
        devices.save(devices.inputs(sd)[-1], devices.inputs(sd))
    assert devices.path().read_bytes() == old
    assert devices.select(devices.inputs(sd), 2).index == 2


def test_duplicate_names_different_host_api_are_distinct(backend):
    sd, _ = backend
    current = devices.inputs(sd)
    chosen = current[1]
    other = replace(chosen, index=3, host_api="ALSA")
    devices.save(chosen, [*current, other])
    assert devices.select([other, chosen]) == chosen


def test_no_default_and_invalid_id(backend):
    sd, records = backend
    sd.default.device = (-1, 0)
    with pytest.raises(ValueError, match="No default"):
        devices.select(devices.inputs(sd))
    with pytest.raises(ValueError, match="unavailable"):
        devices.select(devices.inputs(sd), 0)
    assert devices.select(devices.inputs(sd), 2).index == 2
    records.clear()
    assert devices.inputs(sd) == []


def test_invalid_preference_can_be_reset(backend):
    sd, _ = backend
    devices.path().parent.mkdir(parents=True)
    devices.path().write_text('{"index":2}')
    with pytest.raises(ValueError, match="Invalid audio preference"):
        devices.select(devices.inputs(sd))
    assert devices.select(devices.inputs(sd), "default").index == 1
    cli.main(["devices", "reset"])
    assert devices.select(devices.inputs(sd)).index == 1


def test_selected_native_stereo_capture_and_resample(backend):
    sd, records = backend
    records[2]["max_input_channels"] = 2
    sd.check_input_settings.side_effect = [RuntimeError(), RuntimeError(), None]
    native = Mock()
    native.read.side_effect = lambda n: (np.full((n, 2), 0.2, dtype="f"), False)
    sd.InputStream.return_value = nullcontext(native)
    with audio.microphone(2) as reader:
        data, dropped = reader.read(3200)
    assert data.shape == (3200, 1)
    np.testing.assert_allclose(data[200:], 0.2, atol=0.001)
    assert not dropped
    assert all(call.kwargs["device"] == 2 for call in sd.check_input_settings.call_args_list)
    sd.InputStream.assert_called_once_with(
        device=2, samplerate=44100, channels=2, dtype="float32"
    )


def test_failed_open_releases_capture_lock(backend):
    sd, _ = backend
    sd.InputStream.side_effect = RuntimeError("unplugged")
    with pytest.raises(RuntimeError, match="USB microphone"):
        with audio.microphone(2):
            pass
    with audio.capture_lock():
        pass


def test_unsupported_selection_preserves_preference(backend):
    sd, _ = backend
    cli.main(["devices", "use", "1"])
    sd.check_input_settings.side_effect = RuntimeError()
    with pytest.raises(SystemExit):
        cli.main(["devices", "use", "2"])
    assert devices.preference().name == "Internal microphone"


@pytest.mark.parametrize(
    "flags",
    [
        ["devices", "use", "-1"],
        ["listen", "--device", "-1"],
        ["learn", "Knock", "--personal", "--files", "x", "y", "z", "--device", "0"],
        ["devices", "test", "--seconds", "0"],
        ["devices", "test", "--seconds", "11"],
        ["devices", "test", "--device", "invalid"],
    ],
)
def test_invalid_options(backend, flags):
    sd, _ = backend
    with pytest.raises(SystemExit):
        cli.main(flags)
    sd.InputStream.assert_not_called()


def test_level_check_drops_and_no_history(monkeypatch, capsys):
    stream = Mock()
    stream.read.side_effect = [
        (np.full((RATE // 5, 1), 0.5, dtype="f"), i == 0) for i in range(5)
    ]
    mic = Mock(return_value=nullcontext(stream))
    monkeypatch.setattr(cli, "microphone", mic)
    assert cli.main(["devices", "test", "--seconds", "1", "--device", "default"]) == 0
    mic.assert_called_once_with("default")
    assert "RMS 0.5000 • peak 0.5000 • dropped blocks 1" in capsys.readouterr().out
    assert not devices.path().exists()


@pytest.mark.parametrize("level,message", [(0.0, "nearly silent"), (1.0, "clipping")])
def test_level_warnings(monkeypatch, capsys, level, message):
    stream = Mock()
    stream.read.return_value = (np.full((RATE // 5, 1), level, dtype="f"), False)
    monkeypatch.setattr(cli, "microphone", lambda: nullcontext(stream))
    cli.main(["devices", "test", "--seconds", "1"])
    assert message in capsys.readouterr().out


def test_ai_listener_passes_explicit_device(monkeypatch):
    engine = Mock(labels=("Knock",))
    engine.infer.return_value = np.array([[0.0]]), None
    stream = Mock()
    stream.read.side_effect = [(np.zeros((PATCH, 1), "f"), False), KeyboardInterrupt()]
    mic = Mock(return_value=nullcontext(stream))
    monkeypatch.setattr(live, "Yamnet", lambda: engine)
    monkeypatch.setattr(live, "microphone", mic)
    assert cli.main(["listen", "--ai", "--watch", "Knock", "--device", "2"]) == 130
    mic.assert_called_once_with(2)


def test_classic_and_learning_pass_temporary_device(monkeypatch):
    learn = Mock()
    listen = Mock()
    monkeypatch.setattr(cli, "learn", learn)
    monkeypatch.setattr(cli, "listen", listen)
    cli.main(["learn", "Bell", "--device", "default"])
    assert learn.call_args.kwargs["device"] == "default"
    cli.main(["listen", "--device", "2"])
    assert listen.call_args.args[1] == 2


def test_all_dropped_level_check(monkeypatch):
    stream = Mock()
    stream.read.return_value = (np.zeros((RATE // 5, 1), "f"), True)
    monkeypatch.setattr(cli, "microphone", lambda: nullcontext(stream))
    with pytest.raises(SystemExit):
        cli.main(["devices", "test", "--seconds", "1"])
