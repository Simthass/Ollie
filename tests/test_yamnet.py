import hashlib
import io
import os
import sys
import wave
from unittest.mock import Mock

import numpy as np
import pytest

from ollie import cli, models, yamnet


@pytest.fixture
def assets(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    files = {
        models.GRAPH: b"sample graph",
        models.LABELS: (
            "index,mid,display_name\n" + "".join(f'{i},id,"Label, {i}"\n' for i in range(521))
        ).encode(),
    }
    monkeypatch.setattr(
        models,
        "ASSETS",
        {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items()},
    )

    def download(url, timeout):
        assert url.startswith(models.BASE_URL + "/")
        return io.BytesIO(files[url.split("/")[-1]])

    monkeypatch.setattr(models, "urlopen", download)
    return files


def test_install_reuse_and_remove(assets, monkeypatch):
    assert models.status() == "missing"
    assert cli.main(["model", "install"]) == 0
    assert models.status() == "verified"
    monkeypatch.setattr(models, "urlopen", Mock(side_effect=AssertionError("offline")))
    models.install()
    extra = models.directory() / "keep.txt"
    extra.touch()
    assert cli.main(["model", "remove"]) == 0
    assert extra.exists()
    assert models.status() == "missing"


def test_cannot_load_without_install(assets, capsys):
    with pytest.raises(SystemExit) as err:
        cli.main(["model", "verify"])
    assert err.value.code == 1
    assert "ollie model install" in capsys.readouterr().err


def test_failed_second_download(assets, monkeypatch):
    monkeypatch.setattr(
        models,
        "urlopen",
        Mock(side_effect=[io.BytesIO(assets[models.GRAPH]), TimeoutError("interrupted")]),
    )
    with pytest.raises(RuntimeError, match="download"):
        models.install()
    assert not list(models.directory().iterdir())


@pytest.mark.parametrize("invalid", [b"sample graphs", b"sample grapX", b""])
def test_reject_untrusted_download(assets, invalid):
    assets[models.GRAPH] = invalid
    with pytest.raises(ValueError, match="Integrity"):
        models.install()
    assert models.status() == "missing"


def test_repair_only_damaged_file(assets, monkeypatch):
    models.install()
    (models.directory() / models.LABELS).write_bytes(b"bad")
    assert models.status() == "incomplete or corrupt"
    with pytest.raises(ValueError, match="Integrity"):
        yamnet.Yamnet()
    download = Mock(wraps=models.urlopen)
    monkeypatch.setattr(models, "urlopen", download)
    models.install()
    download.assert_called_once()
    assert models.status() == "verified"


def test_missing_runtime(assets, monkeypatch):
    models.install()
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="pip install"):
        yamnet.Yamnet()


@pytest.fixture
def engine(assets, monkeypatch):
    models.install()
    runtime = Mock()
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    return yamnet.Yamnet()


def test_runtime_disables_telemetry_and_worker_spinning(engine):
    runtime = sys.modules["onnxruntime"]
    runtime.disable_telemetry_events.assert_called_once_with()
    runtime.SessionOptions.return_value.add_session_config_entry.assert_called_once_with(
        "session.intra_op.allow_spinning", "0"
    )


def test_rank_mean_and_preserve_csv_commas(engine):
    scores = np.zeros((2, 521))
    scores[:, 4] = [0.9, 0]
    scores[:, 3] = [0.6, 0.6]
    engine.session.run.return_value = scores, np.zeros((2, 1024))
    assert engine.classify(np.zeros(16000), 2) == [("Label, 3", 0.6), ("Label, 4", 0.45)]
    args = engine.session.run.call_args.args
    assert args[0] == ["output_0", "output_1"]
    assert args[1]["waveform"].dtype == np.float32


@pytest.mark.parametrize("data", [[], [[0.0]], [np.nan], [np.inf], [1.1], [1]])
def test_bad_waveform(engine, data):
    with pytest.raises(ValueError):
        engine.infer(np.array(data))
    engine.session.run.assert_not_called()


def test_wrong_outputs(engine):
    engine.session.run.return_value = np.zeros((1, 521)), np.zeros((1, 512))
    with pytest.raises(RuntimeError, match="output"):
        engine.infer(np.zeros(16000))


def write_wav(path, rate=16000):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.array([-32768, 0, 16384], dtype="<i2").tobytes())


def test_pcm_conversion(tmp_path):
    path = tmp_path / "sample.wav"
    write_wav(path)
    np.testing.assert_array_equal(yamnet.read_clip(path), [-1, 0, 0.5])


def test_wrong_rate_and_malformed_wav(tmp_path):
    path = tmp_path / "wrong.wav"
    write_wav(path, 4000)
    with pytest.raises(ValueError, match="8 and 192 kHz"):
        yamnet.read_clip(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="WAV"):
        yamnet.read_clip(path)


@pytest.mark.skipif(os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed YAMNet")
def test_installed_model_offline(monkeypatch):
    monkeypatch.setattr(models, "urlopen", Mock(side_effect=AssertionError("offline")))
    model = yamnet.Yamnet()
    samples = np.zeros(16000, dtype=np.float32)
    scores, embeddings = model.infer(samples)
    assert scores.shape == (2, 521)
    assert embeddings.shape == (2, 1024)
    assert model.classify(samples, 1)[0][0] == "Silence"
