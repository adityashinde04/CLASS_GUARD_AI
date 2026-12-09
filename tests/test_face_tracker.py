import pytest

from src.face_tracker import FaceTracker, centre_distance, iou


def test_iou_of_identical_boxes_is_one():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_of_disjoint_boxes_is_zero():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_partial_overlap():
    # Intersection 5x5=25, union 100+100-25=175
    assert iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25 / 175)


def test_centre_distance():
    assert centre_distance((0, 0, 10, 10), (0, 0, 20, 10)) == pytest.approx(5.0)


def test_ids_are_stable_across_small_movements():
    tracker = FaceTracker(iou_threshold=0.3)

    first = tracker.update([(0, 0, 100, 100), (200, 0, 300, 100)], now=0.0)
    second = tracker.update([(5, 2, 105, 102), (205, 2, 305, 102)], now=0.1)

    assert [track for _, track in first] == [1, 2]
    assert [track for _, track in second] == [1, 2]


def test_new_face_gets_a_new_id():
    tracker = FaceTracker()
    tracker.update([(0, 0, 100, 100)], now=0.0)

    matches = tracker.update([(0, 0, 100, 100), (300, 300, 400, 400)], now=0.1)

    assert [track for _, track in matches] == [1, 2]


def test_expired_track_is_replaced():
    tracker = FaceTracker(max_age=0.5)
    tracker.update([(0, 0, 100, 100)], now=0.0)

    # 2 seconds later the old track has expired, so a different ID is issued.
    matches = tracker.update([(0, 0, 100, 100)], now=2.0)

    assert matches[0][1] == 2


def test_reset_restarts_ids():
    tracker = FaceTracker()
    tracker.update([(0, 0, 100, 100)], now=0.0)
    tracker.reset()

    assert tracker.update([(0, 0, 100, 100)], now=0.1)[0][1] == 1
