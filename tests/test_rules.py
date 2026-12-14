import json
import os
from pathlib import Path

import pytest

from ollie import catalog, cli, rules
from ollie.yamnet import CLASSES, load_labels


@pytest.fixture
def labels(monkeypatch):
    entries = [f"Label {i}" for i in range(CLASSES)]
    entries[0] = "Speech"
    entries[69:71] = ["Dog", "Bark"]
    entries[349:351] = ["Doorbell", "Ding-dong"]
    entries[353] = "Knock"
    entries[384] = "Telephone bell ringing"
    monkeypatch.setattr(cli, "load_labels", lambda: entries)
    return entries


def test_category_partition():
    indices = [i for group in catalog.CATEGORIES.values() for i in group]
    assert sorted(indices) == list(range(CLASSES))


def test_search_words_and_category(labels, capsys):
    cli.main(["sounds", "RINGING bell", "--category", "Phones"])
    assert capsys.readouterr().out.split() == ["@phones", "Telephone", "bell", "ringing"]
    cli.main(["sounds", "bell", "--category", "doors"])
    assert capsys.readouterr().out.split() == ["@doors", "Doorbell"]
    cli.main(["sounds", "nonexistent"])
    assert "No matching" in capsys.readouterr().out


def test_category_list_without_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.main(["sounds", "--categories"]) == 0
    assert "@doors" in capsys.readouterr().out


def test_select_category_and_exact_label_once(labels):
    indices = catalog.watch_indices(labels, ["knock", "@doors", "Knock", "DOORBELL"])
    assert indices[0] == 353
    assert len(indices) == len(set(indices)) == len(catalog.CATEGORIES["doors"])


def test_defaults_do_not_write_config(labels):
    assert tuple(rules.load(labels)) == rules.DEFAULT_WATCH
    assert not rules.path().exists()


def test_edit_and_reopen(labels, capsys):
    cli.main(["rules", "set", "@pets", "--threshold", "0.55", "--no-desktop"])
    cli.main(["rules", "set", "bark", "--desktop", "--cooldown", "0"])
    saved = rules.load(labels)
    assert saved["Dog"] == rules.Rule(0.55, 6, False)
    assert saved["Bark"] == rules.Rule(0.55, 0, True)
    assert saved["Doorbell"] == rules.Rule()
    assert rules.path().stat().st_mode & 0o077 == 0
    capsys.readouterr()
    cli.main(["rules", "list"])
    assert "Bark" in capsys.readouterr().out
    cli.main(["rules", "remove", "@pets"])
    assert tuple(rules.load(labels)) == rules.DEFAULT_WATCH


def test_ephemeral_overrides(labels):
    rules.update(labels, ["Doorbell"], threshold=0.8, cooldown=12, desktop=False)
    before = rules.path().read_bytes()
    selected = rules.resolve(labels, ["@doors", "Speech"], 0.45)
    assert selected[349] == rules.Rule(0.45, 12, False)
    assert selected[0] == rules.Rule(0.45)
    assert rules.path().read_bytes() == before
    assert rules.resolve(labels, [], None)[349].threshold == 0.8


def test_empty_list_and_reset(labels):
    cli.main(["rules", "remove", "@doors"])
    assert rules.load(labels) == {}
    with pytest.raises(ValueError, match="No AI sounds"):
        rules.resolve(labels, [], None)
    assert list(rules.resolve(labels, ["Knock"], None)) == [353]
    cli.main(["rules", "reset"])
    assert not rules.path().exists()
    assert tuple(rules.load(labels)) == rules.DEFAULT_WATCH


@pytest.mark.parametrize(
    "args",
    [
        ["Knock", "--threshold", "0"],
        ["@doors", "--threshold", "nan"],
        ["Knock", "--threshold", "1.01"],
        ["Knock", "--cooldown", "-1"],
        ["Dog", "--cooldown", "inf"],
        ["Dog", "--cooldown", "86401"],
        ["Knock", "@oops"],
        ["Speech", "Typoo"],
    ],
)
def test_invalid_updates_leave_file_unchanged(labels, args):
    rules.update(labels, ["Bark"])
    before = rules.path().read_bytes()
    with pytest.raises(SystemExit) as err:
        cli.main(["rules", "set", *args])
    assert err.value.code == 1
    assert rules.path().read_bytes() == before


@pytest.mark.parametrize(
    "data",
    [
        "{",
        "[]",
        '{"Unknown":{}}',
        '{"Knock":{"threshold":true}}',
        '{"Dog":{"desktop":0}}',
        '{"Speech":{"cooldown":null}}',
        '{"Knock":{"typo":1}}',
    ],
)
def test_malformed_file_preserved_until_reset(labels, data):
    path = rules.path()
    path.parent.mkdir(parents=True)
    path.write_text(data)
    with pytest.raises(ValueError, match="rules reset"):
        rules.update(labels, ["Dog"])
    assert path.read_text() == data
    cli.main(["rules", "reset"])
    assert not path.exists()


def test_write_failure_preserves_saved_settings(labels, monkeypatch):
    rules.update(labels, ["Speech"])
    path = rules.path()
    before = json.loads(path.read_text())

    def fail(*args):
        raise OSError("failed rename")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        rules.update(labels, ["Dog"])
    assert json.loads(path.read_text()) == before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.skipif(
    os.getenv("OLLIE_TEST_YAMNET") != "1", reason="requires installed class map"
)
def test_real_catalog():
    labels = load_labels()
    assert len(catalog.search(labels, "", None)) == CLASSES
    assert catalog.search(labels, "doorbell", "doors") == [("doors", "Doorbell")]
    assert catalog.search(labels, "bark", "pets") == [("pets", "Bark")]
    for group in catalog.CATEGORIES:
        indices = catalog.watch_indices(labels, ["@" + group])
        assert catalog.watch_indices(labels, [labels[i] for i in indices]) == indices
