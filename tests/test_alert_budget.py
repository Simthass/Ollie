from unittest.mock import Mock

import pytest

from ollie import alert_budget, audio, history


def test_sliding_budget_boundary():
    budget = alert_budget.Budget()
    assert budget.allow(2, 0)
    assert budget.allow(2, 10)
    assert not budget.allow(2, 59.99)
    assert budget.allow(2, 60)
    assert not budget.allow(2, 60.1)
    assert budget.allow(0, 61)


def test_budget_applies_to_popups_not_history(monkeypatch):
    alert_budget.configure(1)
    monkeypatch.setattr(alert_budget, "_budget", alert_budget.Budget())
    monkeypatch.setattr(audio.shutil, "which", lambda _: "/usr/bin/notify-send")
    delivery = Mock()
    monkeypatch.setattr(audio.subprocess, "run", delivery)
    history.set_recording(True)
    audio.notify("Bell", 0.9)
    audio.notify("Knock", 0.9)
    assert delivery.call_count == 1
    assert len(history.recent()) == 2
    alert_budget.path().write_text("bad")
    assert not alert_budget.allow()


@pytest.mark.parametrize("value", [-1, 61, True])
def test_invalid_budget(value):
    with pytest.raises(ValueError):
        alert_budget.configure(value)
