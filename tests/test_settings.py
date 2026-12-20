import pytest

from ollie import devices, rules, settings


def test_edit_rule(monkeypatch):
    monkeypatch.setattr(settings, "load_labels", lambda: list(rules.DEFAULT_WATCH))
    labels, saved = settings.edit_rule("Knock", rules.Rule(threshold=0.8))
    assert saved["Knock"].threshold == 0.8
    assert len(saved) == 3
    assert "Knock" not in settings.edit_rule("Knock", None)[1]
    with pytest.raises(ValueError):
        settings.edit_rule("unknown", rules.Rule())


def test_input_identity_refresh(monkeypatch):
    item = devices.InputDevice(7, "Mic", "API", 1, 48000, True)
    monkeypatch.setattr(devices, "backend", lambda: object())
    monkeypatch.setattr(devices, "inputs", lambda sd: [item])
    monkeypatch.setattr(settings, "_input_format", lambda sd, index: (16000, 1))
    assert settings.choose_input(item.identity)[1] == item.identity
    assert settings.choose_input(None)[1] is None
    with pytest.raises(ValueError):
        settings.choose_input(devices.Identity("Gone", "API"))
