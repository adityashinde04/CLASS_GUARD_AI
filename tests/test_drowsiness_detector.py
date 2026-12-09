import pytest

from config import ALERT, DROWSY, UNCERTAIN, DetectionSettings
from src.drowsiness_detector import DrowsinessDetector


OPEN = 0.30
CLOSED = 0.10


@pytest.fixture
def settings():
    return DetectionSettings(
        ear_threshold=0.21,
        ear_smoothing=1.0,
        closure_seconds=1.5,
        blink_min_seconds=0.05,
        blink_max_seconds=0.5,
        slow_blink_seconds=0.3,
        slow_blink_window=20.0,
        slow_blink_count=3,
        recovery_seconds=0.5,
        drowsy_score_threshold=0.6,
    )


@pytest.fixture
def detector(settings):
    return DrowsinessDetector(settings)


def test_open_eyes_are_alert(detector):
    state = detector.update(1, OPEN, OPEN, now=0.0)
    assert state.state == ALERT
    assert state.closure_seconds == 0.0


def test_single_blink_is_not_drowsiness(detector):
    detector.update(1, OPEN, OPEN, now=0.0)
    detector.update(1, CLOSED, CLOSED, now=0.1)
    state = detector.update(1, OPEN, OPEN, now=0.3)

    assert state.state == ALERT
    assert state.blinks == 1
    assert state.score < detector.settings.drowsy_score_threshold


def test_prolonged_closure_becomes_drowsy(detector):
    detector.update(1, CLOSED, CLOSED, now=0.0)
    detector.update(1, CLOSED, CLOSED, now=1.0)
    state = detector.update(1, CLOSED, CLOSED, now=1.6)

    assert state.state == DROWSY
    assert state.closure_seconds == pytest.approx(1.6)
    assert state.score >= 0.7


def test_recovery_hysteresis_then_alert(detector):
    detector.update(1, CLOSED, CLOSED, now=0.0)
    detector.update(1, CLOSED, CLOSED, now=1.6)
    assert detector.update(1, CLOSED, CLOSED, now=1.7).state == DROWSY

    # Eyes reopen: still DROWSY during the hysteresis window...
    assert detector.update(1, OPEN, OPEN, now=1.8).state == DROWSY
    # ...and ALERT once the window passes.
    assert detector.update(1, OPEN, OPEN, now=2.4).state == ALERT


def test_repeated_slow_blinks_become_drowsy(detector):
    now = 0.0

    for _ in range(3):
        detector.update(1, OPEN, OPEN, now=now)
        detector.update(1, CLOSED, CLOSED, now=now + 0.05)
        state = detector.update(1, OPEN, OPEN, now=now + 0.4)  # 0.35 s closure
        now += 1.0

    assert state.slow_blinks >= 3
    assert state.state == DROWSY


def test_faces_are_measured_independently(detector):
    detector.update(1, CLOSED, CLOSED, now=0.0)
    detector.update(2, OPEN, OPEN, now=0.0)

    closed_state = detector.update(1, CLOSED, CLOSED, now=1.7)
    open_state = detector.update(2, OPEN, OPEN, now=1.7)

    assert closed_state.state == DROWSY
    assert open_state.state == ALERT
    assert open_state.closure_seconds == 0.0


def test_uncertain_clears_the_closure_timer(detector):
    detector.update(1, CLOSED, CLOSED, now=0.0)
    detector.update(1, CLOSED, CLOSED, now=1.0)

    uncertain = detector.mark_uncertain(1, now=1.1, reason="occluded")
    assert uncertain.state == UNCERTAIN

    # Once measurable again the timer restarts, so a head turn is not a closure.
    state = detector.update(1, OPEN, OPEN, now=1.2)
    assert state.state == ALERT
    assert state.closure_seconds == 0.0


def test_one_eye_occluded_uses_the_other(detector):
    state = detector.update(1, None, OPEN, now=0.0)

    assert state.state == ALERT
    assert state.ear_left is None
    assert state.ear == pytest.approx(OPEN)


def test_no_eye_measurement_is_uncertain(detector):
    state = detector.update(1, None, None, now=0.0)
    assert state.state == UNCERTAIN


def test_prune_drops_forgotten_faces(detector):
    detector.update(1, OPEN, OPEN, now=0.0)
    detector.update(2, OPEN, OPEN, now=0.0)

    detector.prune([2])

    assert 1 not in detector._faces
    assert 2 in detector._faces
