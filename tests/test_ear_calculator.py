import numpy as np
import pytest

from src.ear_calculator import combine, distance, eye_aspect_ratio, is_closed, measure


OPEN_EYE = [(0, 0), (15, -12), (55, -12), (70, 0), (55, 12), (15, 12)]
CLOSED_EYE = [(0, 0), (15, -1), (55, -1), (70, 0), (55, 1), (15, 1)]


def test_distance():
    assert distance((0, 0), (3, 4)) == pytest.approx(5.0)


def test_open_eye_ratio():
    # (|p2-p6| + |p3-p5|) / (2 * |p1-p4|) = (24 + 24) / 140
    assert eye_aspect_ratio(OPEN_EYE) == pytest.approx(48 / 140, rel=1e-6)


def test_closed_eye_ratio_is_below_open_eye_ratio():
    assert eye_aspect_ratio(CLOSED_EYE) < eye_aspect_ratio(OPEN_EYE)


def test_requires_six_points():
    with pytest.raises(ValueError):
        eye_aspect_ratio(OPEN_EYE[:5])


def test_zero_width_is_not_measurable():
    collapsed = [(2.0, 3.0)] * 6
    assert eye_aspect_ratio(collapsed) is None


def test_combine_averages_only_available_eyes():
    both = combine(0.30, 0.20)
    assert both.average == pytest.approx(0.25)
    assert both.valid

    one = combine(None, 0.22)
    assert one.average == pytest.approx(0.22)

    none = combine(None, None)
    assert none.average is None
    assert not none.valid


def test_measure_numpy_contour():
    points = np.array(OPEN_EYE, dtype=np.float64)
    assert measure(points) == pytest.approx(eye_aspect_ratio(OPEN_EYE))


def test_measure_rejects_wrong_shape():
    assert measure(np.zeros((5, 2))) is None
    assert measure(None) is None


def test_is_closed_uses_threshold():
    assert is_closed(0.15, 0.21)
    assert not is_closed(0.25, 0.21)
    assert not is_closed(None, 0.21)
