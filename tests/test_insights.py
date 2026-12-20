import csv
import io
import json

from ollie import history, insights
from ollie.cli import main


def test_report_and_filters(capsys):
    history.set_recording(True)
    history.observe(
        [
            history.Event("Knock", "ai", 0.8),
            history.Event("Knock", "ai", 0.7),
            history.Event("Knock", "personal", 0.9),
        ]
    )
    report = insights.summarize(insights.query())
    assert report["total"] == 3
    assert report["sources"] == {"ai": 2, "personal": 1}
    assert report["sounds"][0]["count"] == 2
    assert sum(report["days"].values()) == 3
    assert main(["insights", "--source", "ai", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 2


def test_export_formula_safe():
    buf = io.StringIO()
    insights.export_csv(
        [{"timestamp": 0, "sound": "  =1+1", "source": "personal", "score": 0.9}], buf
    )
    row = list(csv.DictReader(io.StringIO(buf.getvalue())))[0]
    assert row["sound"] == "'  =1+1"
    assert row["timestamp_utc"] == "1970-01-01T00:00:00+00:00"


def test_empty_does_not_create_database():
    assert insights.summarize(insights.query())["total"] == 0
    assert not history.path().exists()
