import pytest

from config import ALERT, DROWSY, UNCERTAIN
from src.database import ClassroomDatabase
from src.detections import PHONE_SOURCE, DetectedObject


@pytest.fixture
def db(tmp_path):
    return ClassroomDatabase(path=tmp_path / "classroom.db")


def test_initialize_creates_empty_history(db):
    assert db.get_sessions() == []
    assert db.get_observations() == []
    assert db.state_totals()["total"] == 0


def test_session_lifecycle_and_totals(db):
    session_id = db.start_session("Webcam 0", "available", "enabled")
    assert session_id == 1

    db.log_observation(session_id, 1, ALERT, 0.31, 0.30, 0.305, 0.0, 0.0, 2, "classroom")
    db.log_observation(session_id, 1, DROWSY, 0.15, 0.16, 0.155, 2.1, 0.92, 2, "classroom")
    db.log_observation(session_id, 2, UNCERTAIN, None, None, None, 0.0, 0.0, 2, "classroom")

    db.finish_session(session_id, frames_processed=240, fps=19.5, notes="period 3")

    session = db.get_session(session_id)

    assert session["ended_at"] is not None
    assert session["frames_processed"] == 240
    assert session["fps"] == pytest.approx(19.5)
    assert session["total_observations"] == 3
    assert session["alert_observations"] == 1
    assert session["drowsy_observations"] == 1
    assert session["uncertain_observations"] == 1
    assert session["notes"] == "period 3"


def test_observation_round_trip(db):
    session_id = db.start_session()

    db.log_observation(
        session_id,
        track_id=7,
        state=DROWSY,
        ear_left=0.12,
        ear_right=0.14,
        ear=0.13,
        closure_seconds=1.9,
        drowsiness_score=0.88,
        faces_visible=3,
        mirage_scene="classroom",
    )

    observation = db.get_observations(session_id)[0]

    assert observation["track_id"] == 7
    assert observation["state"] == DROWSY
    assert observation["ear"] == pytest.approx(0.13)
    assert observation["faces_visible"] == 3
    assert observation["mirage_scene"] == "classroom"


def test_observations_are_filtered_by_session(db):
    first = db.start_session()
    second = db.start_session()

    db.log_observation(first, 1, ALERT)
    db.log_observation(second, 2, DROWSY)

    assert len(db.get_observations(first)) == 1
    assert db.get_observations(first)[0]["track_id"] == 1
    assert db.state_totals(first)[DROWSY] == 0
    assert db.state_totals(second)[DROWSY] == 1


def test_object_history_round_trip(db):
    session_id = db.start_session()

    written = db.log_objects(
        session_id,
        [
            DetectedObject("phone", 0.91, 10, 20, 80, 160, PHONE_SOURCE),
            DetectedObject("chair", 0.55, 100, 100, 240, 260),
        ],
    )

    assert written == 2
    assert len(db.get_objects(session_id)) == 2
    assert db.object_totals(session_id) == {"phone": 1, "chair": 1}
    assert len(db.phone_events(session_id)) == 1
    assert db.phone_events(session_id)[0]["score"] == pytest.approx(0.91)


def test_objects_are_filtered_by_source_and_session(db):
    first = db.start_session()
    second = db.start_session()

    db.log_objects(first, [DetectedObject("phone", 0.8, 0, 0, 10, 10, PHONE_SOURCE)])
    db.log_objects(second, [DetectedObject("desk", 0.6, 0, 0, 10, 10)])

    assert len(db.get_objects(first)) == 1
    assert db.get_objects(source=PHONE_SOURCE)[0]["label"] == "phone"
    assert len(db.phone_events(second)) == 0


def test_clear_all(db):
    session_id = db.start_session()
    db.log_observation(session_id, 1, ALERT)
    db.log_objects(session_id, [DetectedObject("phone", 0.9, 0, 0, 10, 10, PHONE_SOURCE)])

    db.clear_all()

    assert db.get_sessions() == []
    assert db.get_observations() == []
    assert db.get_objects() == []
