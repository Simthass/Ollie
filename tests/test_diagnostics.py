import json
import subprocess
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import audio, cli, devices, diagnostics, history, models, rules, service


@pytest.fixture
def setup(monkeypatch, tmp_path):
    sd = Mock(PortAudioError=RuntimeError)
    sd.query_devices.return_value = [
        {
            "name": "USB input",
            "hostapi": 0,
            "max_input_channels": 1,
            "default_samplerate": 16000,
        }
    ]
    sd.query_hostapis.return_value = [{"name": "ALSA"}]
    sd.default.device = (0, 0)
    monkeypatch.setattr(devices, "backend", lambda: sd)
    monkeypatch.setattr(models, "status", lambda: "verified")
    monkeypatch.setattr(diagnostics, "load_labels", lambda: ("Knock",))
    monkeypatch.setattr(rules, "load", lambda _: {"Knock": rules.Rule()})
    monkeypatch.setattr(diagnostics, "version", lambda _: "1.2.3")
    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/fake")
    return sd


def checks(result):
    return {c["name"]: c for c in result["checks"]}


def test_doctor_is_read_only(setup, capsys, monkeypatch):
    forbidden = Mock(side_effect=AssertionError("unexpected subprocess"))
    monkeypatch.setattr(diagnostics.subprocess, "run", forbidden)
    assert cli.main(["doctor", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert checks(result)["input"]["status"] == "pass"
    assert checks(result)["model"]["status"] == "pass"
    assert checks(result)["service"]["status"] == "warn"
    assert result["summary"]["fail"] == 0
    setup.InputStream.assert_not_called()
    forbidden.assert_not_called()
    assert not devices.path().exists()
    assert not history.path().exists()


def test_input_failure_does_not_hide_other_checks(setup, capsys):
    setup.default.device = (-1, 0)
    assert cli.main(["doctor", "--json"]) == 1
    result = checks(json.loads(capsys.readouterr().out))
    assert result["input"]["status"] == "fail"
    assert result["model"]["status"] == "pass"
    assert result["preferences"]["status"] == "pass"


def test_override_and_inference(setup, monkeypatch):
    setup.default.device = (-1, 0)
    engine = Mock()
    engine.classify.return_value = [("Silence", 0.999)]
    factory = Mock(return_value=engine)
    monkeypatch.setattr(diagnostics, "Yamnet", factory)
    result = checks(diagnostics.report(0, verify=True))
    assert result["input"]["status"] == "pass"
    assert result["inference"]["status"] == "pass"
    factory.assert_called_once()
    samples = engine.classify.call_args.args[0]
    assert samples.shape == (16000,) and not np.any(samples)


def test_bad_inference_label_fails(setup, monkeypatch):
    engine = Mock()
    engine.classify.return_value = [("Dog", 0.99)]
    monkeypatch.setattr(diagnostics, "Yamnet", lambda: engine)
    assert checks(diagnostics.report(verify=True))["inference"]["status"] == "fail"


def test_optional_model_and_runtime(setup, monkeypatch):
    def version(name):
        if name == "onnxruntime":
            raise PackageNotFoundError(name)
        return "0.13.0"

    monkeypatch.setattr(diagnostics, "version", version)
    monkeypatch.setattr(models, "status", lambda: "missing")
    normal = checks(diagnostics.report())
    assert normal["runtime"]["status"] == normal["model"]["status"] == "warn"
    verify = checks(diagnostics.report(verify=True))
    assert verify["runtime"]["status"] == verify["model"]["status"] == "fail"
    monkeypatch.setattr(models, "status", lambda: "incomplete or corrupt")
    assert checks(diagnostics.report())["model"]["status"] == "fail"


@pytest.mark.parametrize(
    "state,code,expected",
    [
        ("active", 0, "pass"),
        ("failed", 3, "fail"),
        ("inactive", 3, "warn"),
        ("", 1, "warn"),
    ],
)
def test_service_query_is_read_only(setup, monkeypatch, state, code, expected):
    path = service.unit_path()
    path.parent.mkdir(parents=True)
    path.write_text(service.MARKER + "\n")
    cmd = Mock(
        return_value=subprocess.CompletedProcess([], code, stdout=state + "\n", stderr="")
    )
    monkeypatch.setattr(diagnostics.subprocess, "run", cmd)
    assert checks(diagnostics.report())["service"]["status"] == expected
    cmd.assert_called_once_with(
        ["/usr/bin/systemctl", "--user", "is-active", "ollie.service"],
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )


def test_service_timeout_and_missing_notifications(setup, monkeypatch):
    path = service.unit_path()
    path.parent.mkdir(parents=True)
    path.write_text(service.MARKER + "\n")
    monkeypatch.setattr(
        diagnostics.subprocess,
        "run",
        Mock(side_effect=subprocess.TimeoutExpired("systemctl", 3)),
    )
    monkeypatch.setattr(
        diagnostics.shutil,
        "which",
        lambda name: "/usr/bin/systemctl" if name == "systemctl" else None,
    )
    result = checks(diagnostics.report())
    assert result["service"]["status"] == "warn"
    assert result["notifications"]["status"] == "warn"


def test_corrupt_preferences_reliably_reported(setup):
    history.path().parent.mkdir(parents=True)
    history.path().write_bytes(b"broken")
    assert checks(diagnostics.report())["preferences"]["status"] == "fail"


def test_microphone_announce_flag(setup, capsys):
    setup.InputStream.return_value = nullcontext(Mock())
    with audio.microphone(0, announce=False):
        pass
    assert capsys.readouterr().out == ""
