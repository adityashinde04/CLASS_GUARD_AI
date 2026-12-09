"""Unit tests for the shared object boxes and Mirage coordinate conversion."""

import numpy as np

from src.detections import (
    MIRAGE_SOURCE,
    PHONE_SOURCE,
    DetectedObject,
    draw_objects,
    from_mirage,
    highest_phone_score,
    is_phone,
)


def test_mirage_boxes_are_scaled_from_thousandths():
    objects = from_mirage(
        [{"name": "laptop", "bbox": [100, 200, 300, 400], "score": 0.8}],
        frame_width=640,
        frame_height=480,
    )

    assert len(objects) == 1
    box = objects[0]
    assert (box.x1, box.y1, box.x2, box.y2) == (64.0, 96.0, 192.0, 192.0)
    assert box.source == MIRAGE_SOURCE
    assert box.label == "laptop"


def test_mirage_boxes_are_clipped_to_the_frame():
    box = from_mirage(
        [{"name": "flag", "bbox": [0, 0, 1000, 1000], "score": 0.5}],
        frame_width=512,
        frame_height=384,
    )[0]

    assert box.x2 <= 512
    assert box.y2 <= 384


def test_corrupt_entries_are_skipped():
    objects = from_mirage(
        [
            {"name": "", "bbox": [0, 0, 10, 10], "score": 0.5},
            {"name": "chair", "bbox": [0, 0, 10], "score": 0.5},
            {"name": "chair", "bbox": ["a", "b", "c", "d"], "score": 0.5},
            {"name": "chair", "bbox": [0, 0, 0, 0], "score": 0.5},
        ],
        frame_width=640,
        frame_height=480,
    )

    assert objects == []


def test_phone_labels_are_recognised():
    assert is_phone("phone")
    assert is_phone("Cell Phone")
    assert is_phone("smartphone")
    assert not is_phone("laptop")
    assert not is_phone("")


def test_drawing_changes_the_canvas():
    canvas = np.zeros((240, 320, 3), dtype=np.uint8)

    draw_objects(
        canvas,
        [
            DetectedObject("phone", 0.9, 10, 10, 80, 120, PHONE_SOURCE),
            DetectedObject("chair", 0.5, 100, 100, 200, 200),
        ],
    )

    assert canvas.sum() > 0


def test_highest_phone_score():
    objects = [
        DetectedObject("chair", 0.7, 0, 0, 10, 10),
        DetectedObject("phone", 0.4, 0, 0, 10, 10, PHONE_SOURCE),
        DetectedObject("phone", 0.6, 0, 0, 10, 10, PHONE_SOURCE),
    ]

    assert highest_phone_score(objects) == 0.6
    assert highest_phone_score([]) == 0.0
