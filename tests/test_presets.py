import pytest

from ollie import presets, rules


def test_presets_roundtrip(monkeypatch):
    monkeypatch.setattr(presets, "load_labels", lambda: list(rules.DEFAULT_WATCH))
    original = {"Knock": rules.Rule(threshold=0.7, mode="strict")}
    rules.save(original)
    presets.save("Focus")
    rules.save({"Doorbell": rules.Rule()})
    with pytest.raises(ValueError, match="exists"):
        presets.save("Focus")
    presets.use("Focus")
    assert rules.load(rules.DEFAULT_WATCH) == original
    assert presets.names() == ["Focus"]
    presets.remove("Focus")
    assert presets.names() == []


def test_invalid_preset_does_not_modify_rules(monkeypatch):
    monkeypatch.setattr(presets, "load_labels", lambda: list(rules.DEFAULT_WATCH))
    original = {"Knock": rules.Rule()}
    rules.save(original)
    presets.save("Focus")
    presets.path("Focus").write_text('{"revision":"invalid"}')
    with pytest.raises(ValueError):
        presets.use("Focus")
    assert rules.load(rules.DEFAULT_WATCH) == original
