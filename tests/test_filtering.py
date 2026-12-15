import json

import numpy as np
import pytest

from ollie import cli, rules
from ollie.filtering import AlertFilter
from ollie.rules import Rule


def alerts(values, **options):
    gate = AlertFilter({0: Rule(**options)})
    return [
        i
        for i, value in enumerate(values)
        if gate.process(np.array([value], dtype="f"), i * 0.24) is not None
    ]


@pytest.mark.parametrize("mode", ["balanced", "strict"])
def test_reject_isolated_peaks(mode):
    assert alerts([0.01, 0.99, 0, 0.8, 0.05], mode=mode) == []


def test_balanced_checks_peak_support_and_mean():
    assert alerts([0.36, 0.23]) == [1]
    assert alerts([0.23, 0.36]) == [1]
    assert alerts([0.34, 0.34]) == []
    assert alerts([0.90, 0.10]) == []
    assert alerts([0.35, 0.18]) == []
    assert alerts([0.35, 0.35]) == [1]


def test_strict_requires_two_consecutive_full_hits():
    assert alerts([0.9, 0.3, 0.35, 0.35], mode="strict") == [3]


def test_strong_peak_does_not_bypass_custom_threshold():
    assert alerts([0.8, 0.87, 0.82], threshold=0.9) == []


@pytest.mark.parametrize("mode", ["balanced", "strict"])
def test_held_sound_does_not_repeat_after_cooldown(mode):
    assert alerts([0.9] * 100, mode=mode) == [1]
    assert alerts([0.9, 0.9, 0.01, 0.9, 0.9, 0.01, 0.01, 0.9, 0.9], mode=mode, cooldown=0) == [
        1,
        8,
    ]


def test_rearm_needs_evidence_after_cooldown():
    assert alerts([0.9, 0.9, 0, 0, 0.9, 0.9, 0.9], cooldown=0.96) == [1, 6]


def test_instant_preserves_repeated_alerts():
    assert alerts([0.9] * 4, mode="instant", cooldown=0) == [0, 1, 2, 3]
    assert alerts([0.9] * 4, mode="instant", cooldown=0.48) == [0, 2]


def test_gap_discards_confirmation_and_preserves_deadline():
    gate = AlertFilter({0: Rule(cooldown=2)})
    high = np.array([0.9])
    assert gate.process(high, 0) is None
    gate.reset_evidence()
    assert gate.process(high, 0.5) is None
    assert gate.process(high, 1) == (0, 0.9)
    gate.reset_evidence()
    assert gate.process(high, 1.5) is None
    assert gate.process(high, 2.9) is None
    assert gate.process(high, 3) is None
    assert gate.process(high, 3.5) == (0, 0.9)


def test_independent_labels_and_modes():
    gate = AlertFilter({0: Rule(mode="strict"), 1: Rule(mode="instant")})
    assert gate.process(np.array([0.8, 0.9]), 0) == (1, 0.9)
    assert gate.process(np.array([0.7, 0.9]), 0.24) == (0, 0.8)


def test_only_winner_starts_cooldown():
    gate = AlertFilter({0: Rule(), 1: Rule()})
    scores = np.array([0.9, 0.8])
    assert gate.process(scores, 0) is None
    assert gate.process(scores, 0.24) == (0, 0.9)
    assert gate.process(scores, 0.48) == (1, 0.8)


def test_legacy_settings_and_cli_override(monkeypatch, capsys):
    labels = ["Knock", "Doorbell"]
    monkeypatch.setattr(cli, "load_labels", lambda: labels)
    path = rules.path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"Knock": {"threshold": 0.2, "cooldown": 12, "desktop": False}}))
    assert rules.load(labels)["Knock"] == Rule(0.2, 12, False, "balanced")
    cli.main(["rules", "set", "Knock", "--mode", "strict"])
    assert "strict" in capsys.readouterr().out
    before = path.read_bytes()
    assert rules.resolve(labels, [], None, "instant")[0] == Rule(0.2, 12, False, "instant")
    assert rules.resolve(labels, [], None)[0].mode == "strict"
    assert path.read_bytes() == before


def test_bad_persisted_mode_does_not_rewrite_file():
    path = rules.path()
    path.parent.mkdir(parents=True)
    path.write_text('{"Knock":{"mode":"invalid"}}')
    with pytest.raises(ValueError, match="strict"):
        rules.load(["Knock"])
    assert "invalid" in path.read_text()


@pytest.mark.parametrize(
    "args",
    [
        ["listen", "--mode", "strict"],
        ["listen", "--ai", "--mode", "invalid"],
        ["rules", "set", "Knock", "--mode", "invalid"],
    ],
)
def test_reject_invalid_mode_flags(args):
    with pytest.raises(SystemExit) as err:
        cli.main(args)
    assert err.value.code == 2


def test_overlap_sorted_and_limit_preserves_remaining_candidates():
    gate = AlertFilter({i: Rule() for i in range(4)})
    scores = np.array([0.6, 0.8, 0.9, 0.8])
    assert gate.process_many(scores, 0) == []
    assert gate.process_many(scores, 0.24) == [(2, 0.9), (1, 0.8), (3, 0.8)]
    assert gate.process_many(scores, 0.48) == [(0, 0.6)]
    assert gate.process_many(scores, 0.72) == []


def test_overlap_independent_cooldowns_and_thresholds():
    gate = AlertFilter(
        {
            0: Rule(mode="instant", cooldown=2),
            1: Rule(mode="instant", cooldown=4),
            2: Rule(mode="instant", threshold=0.9),
        }
    )
    scores = np.array([0.7, 0.8, 0.85])
    assert gate.process_many(scores, 0) == [(1, 0.8), (0, 0.7)]
    assert gate.process_many(scores, 2) == [(0, 0.7)]
    assert gate.process_many(scores, 4) == [(1, 0.8), (0, 0.7)]


@pytest.mark.parametrize("limit", [0, 11])
def test_invalid_limit_never_consumes_a_frame(limit):
    gate = AlertFilter({0: Rule()})
    with pytest.raises(ValueError):
        gate.process_many(np.ones(1), 0, limit=limit)
    assert gate.process_many(np.ones(1), 0.24) == []
