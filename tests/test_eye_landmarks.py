from types import SimpleNamespace

import numpy as np
import pytest

from src.eye_landmarks import (
    LEFT_EYE,
    REQUIRED_LANDMARKS,
    RIGHT_EYE,
    extract_eyes,
    face_bbox,
    to_pixels,
)


def make_points(width=200.0, height=260.0) -> np.ndarray:
    xs = np.linspace(0.0, width, REQUIRED_LANDMARKS)
    ys = np.linspace(0.0, height, REQUIRED_LANDMARKS)
    points = np.column_stack([xs, ys])

    for index, (dx, dy) in zip(RIGHT_EYE, [(0, 0), (15, -12), (55, -12), (70, 0), (55, 12), (15, 12)]):
        points[index] = (40 + dx, 100 + dy)

    for index, (dx, dy) in zip(LEFT_EYE, [(0, 0), (15, -12), (55, -12), (70, 0), (55, 12), (15, 12)]):
        points[index] = (100 + dx, 100 + dy)

    return points


def test_extract_eyes_returns_two_contours():
    eyes = extract_eyes(make_points())

    assert eyes is not None
    assert eyes.usable
    assert eyes.right.shape == (6, 2)
    assert eyes.left.shape == (6, 2)
    assert eyes.right_contour.shape[0] == 16


def test_short_mesh_is_rejected():
    assert extract_eyes(np.zeros((100, 2))) is None
    assert extract_eyes(None) is None


def test_non_finite_points_are_rejected():
    points = make_points()
    points[RIGHT_EYE[0]] = (np.nan, 10.0)

    assert extract_eyes(points) is None


def test_face_bbox_covers_the_mesh():
    points = make_points()
    x1, y1, x2, y2 = face_bbox(points, padding=0.0)

    assert x1 == pytest.approx(points[:, 0].min())
    assert x2 == pytest.approx(points[:, 0].max())
    assert y2 > y1


def test_to_pixels_converts_normalised_landmarks():
    landmarks = [SimpleNamespace(x=0.5, y=0.25), SimpleNamespace(x=1.0, y=1.0)]

    pixels = to_pixels(landmarks, 640, 480)

    assert pixels[0] == pytest.approx([320.0, 120.0])
    assert pixels[1] == pytest.approx([640.0, 480.0])
