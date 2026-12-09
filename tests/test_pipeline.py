import numpy as np
import pytest

from config import ALERT, DROWSY, NOT_DETECTED, UNCERTAIN, DetectionSettings
from src.detections import PHONE_SOURCE, DetectedObject
from src.eye_landmarks import LEFT_EYE, REQUIRED_LANDMARKS, RIGHT_EYE, face_bbox
from src.face_detector import FaceObservation
from src.pipeline import ClassroomPipeline


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def landmarks(open_eye: bool, offset: float = 0.0) -> np.ndarray:
    points = np.zeros((REQUIRED_LANDMARKS, 2), dtype=np.float64)
    points[:, 0] = np.linspace(0, 200, REQUIRED_LANDMARKS) + offset
    points[:, 1] = np.linspace(0, 260, REQUIRED_LANDMARKS)

    gap = 12 if open_eye else 1
    contour = [(0, 0), (15, -gap), (55, -gap), (70, 0), (55, gap), (15, gap)]

    for index, (dx, dy) in zip(RIGHT_EYE, contour):
        points[index] = (40 + dx + offset, 100 + dy)

    for index, (dx, dy) in zip(LEFT_EYE, contour):
        points[index] = (100 + dx + offset, 100 + dy)

    return points


def observation(open_eye: bool, offset: float = 0.0) -> FaceObservation:
    points = landmarks(open_eye, offset)
    return FaceObservation(bbox=face_bbox(points), landmarks=points)


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces
        self.closed = False

    def detect(self, _frame):
        return self.faces

    def close(self):
        self.closed = True


@pytest.fixture
def settings():
    return DetectionSettings(
        ear_threshold=0.21,
        ear_smoothing=1.0,
        closure_seconds=1.5,
        recovery_seconds=0.0,
        min_face_size=60,
    )


def test_no_face_is_not_detected(settings):
    pipeline = ClassroomPipeline(detector=FakeDetector([]), settings=settings)

    analysis = pipeline.process(FRAME, now=0.0)

    assert analysis.state == NOT_DETECTED
    assert analysis.face_count == 0
    assert analysis.annotated.shape == FRAME.shape


def test_open_eyes_are_alert(settings):
    pipeline = ClassroomPipeline(detector=FakeDetector([observation(True)]), settings=settings)

    analysis = pipeline.process(FRAME, now=0.0)

    assert analysis.face_count == 1
    assert analysis.faces[0].state == ALERT
    assert analysis.faces[0].ear == pytest.approx(48 / 140, rel=1e-5)


def test_eyes_closed_long_enough_are_drowsy(settings):
    detector = FakeDetector([observation(False)])
    pipeline = ClassroomPipeline(detector=detector, settings=settings)

    pipeline.process(FRAME, now=0.0)
    pipeline.process(FRAME, now=0.5)
    analysis = pipeline.process(FRAME, now=1.6)

    assert analysis.faces[0].state == DROWSY
    assert analysis.state == DROWSY
    assert analysis.drowsy == 1


def test_faces_do_not_share_measurements(settings):
    detector = FakeDetector([observation(False, offset=0.0), observation(True, offset=300.0)])
    pipeline = ClassroomPipeline(detector=detector, settings=settings)

    # Frames arrive continuously, so refresh inside the tracker's max_age.
    pipeline.process(FRAME, now=0.0)
    pipeline.process(FRAME, now=0.8)
    analysis = pipeline.process(FRAME, now=1.7)

    by_track = {face.track_id: face for face in analysis.faces}

    assert len(by_track) == 2
    assert by_track[1].state == DROWSY
    assert by_track[2].state == ALERT
    assert analysis.alert == 1
    assert analysis.drowsy == 1


def test_tiny_face_is_uncertain(settings):
    tiny = observation(True)
    scale = 0.2
    tiny.landmarks = tiny.landmarks * scale
    tiny.bbox = face_bbox(tiny.landmarks)

    pipeline = ClassroomPipeline(detector=FakeDetector([tiny]), settings=settings)
    analysis = pipeline.process(FRAME, now=0.0)

    assert analysis.faces[0].state == UNCERTAIN
    assert "small" in analysis.faces[0].reason


def test_phones_and_objects_are_counted_and_drawn(settings):
    pipeline = ClassroomPipeline(detector=FakeDetector([]), settings=settings)
    phones = [DetectedObject("phone", 0.9, 10, 10, 80, 120, PHONE_SOURCE)]
    objects = [DetectedObject("chair", 0.6, 100, 100, 200, 200)]

    analysis = pipeline.process(FRAME, now=0.0, phones=phones, objects=objects)

    assert analysis.phone_count == 1
    assert analysis.phone_alert
    assert analysis.phone_score == pytest.approx(0.9)
    assert analysis.object_count == 1
    assert analysis.annotated.sum() > 0


def test_no_phones_means_no_alert(settings):
    pipeline = ClassroomPipeline(detector=FakeDetector([]), settings=settings)

    analysis = pipeline.process(FRAME, now=0.0)

    assert analysis.phone_count == 0
    assert not analysis.phone_alert
    assert analysis.phone_score == 0.0


def test_close_releases_detector(settings):
    detector = FakeDetector([])
    pipeline = ClassroomPipeline(detector=detector, settings=settings)

    pipeline.close()

    assert detector.closed
