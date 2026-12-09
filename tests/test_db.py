import pytest

from src.db import Database


@pytest.fixture
def db(tmp_path):
    return Database(db_path=tmp_path / "detections.db")


def test_initialize_creates_table(db, tmp_path):
    assert (tmp_path / "detections.db").exists()
    assert db.get_history() == []


def test_add_detection_returns_id_and_persists(db):
    first_id = db.add_detection(
        "Image", "phone.jpg", 2, 0.85, "outputs/annotated/phone.png"
    )
    second_id = db.add_detection("Video", "clip.mp4", 5, 0.7)

    assert (first_id, second_id) == (1, 2)

    history = db.get_history()

    assert len(history) == 2
    # Newest first
    assert history[0]["source_type"] == "Video"
    assert history[0]["source_name"] == "clip.mp4"
    assert history[0]["total_detections"] == 5
    assert history[0]["avg_confidence"] == pytest.approx(0.7)
    assert history[0]["output_path"] == ""
    assert history[1]["output_path"] == "outputs/annotated/phone.png"


def test_history_limit_and_source_filter(db):
    db.add_detection("Image", "a.jpg", 1, 0.5)
    db.add_detection("Video", "b.mp4", 2, 0.6)
    db.add_detection("Image", "c.jpg", 3, 0.7)

    limited = db.get_history(limit=2)
    assert len(limited) == 2
    assert [row["source_name"] for row in limited] == ["c.jpg", "b.mp4"]

    images = db.get_history(source_type="Image")
    assert [row["source_name"] for row in images] == ["c.jpg", "a.jpg"]

    assert db.get_history(source_type="Live") == []


def test_clear_history(db):
    db.add_detection("Live", "Webcam 0", 4, 0.9)
    db.clear_history()

    assert db.get_history() == []


def test_invalid_database_type(tmp_path):
    with pytest.raises(ValueError):
        Database(db_type="mysql", db_path=tmp_path / "x.db")
