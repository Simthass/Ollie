import pytest

from ollie import feedback, history


def test_review_and_delete_cascade():
    history.set_recording(True)
    history.observe([history.Event("Bell", "ai", 0.7), history.Event("Bell", "ai", 0.8)])
    first, second = feedback.reviewed()
    feedback.mark(first["id"], "correct")
    feedback.mark(second["id"], "incorrect")
    assert feedback.summary()["sounds"][0]["reviewed_precision"] == 0.5
    feedback.mark(first["id"], "clear")
    assert feedback.summary()["sounds"][0]["unreviewed"] == 1
    history.clear()
    history.observe([history.Event("Bell", "ai", 0.75)])
    assert feedback.reviewed()[0]["verdict"] is None


def test_feedback_missing_events():
    with pytest.raises(ValueError):
        feedback.mark(1, "correct")
    assert feedback.reviewed() == []
    assert not history.path().exists()
