"""Integration tests against the local Mirage weights.

These are skipped when models/v1/cactus/mirage.cact is absent. They run real
inference; no result is stubbed.
"""

import cv2
import numpy as np
import pytest

from config import MIRAGE_WEIGHTS
from src.mirage_engine import MirageEngine


pytestmark = pytest.mark.skipif(
    not MIRAGE_WEIGHTS.is_file(),
    reason="local Mirage weights not installed (models/v1/cactus/mirage.cact)",
)


def classroom_like_image() -> np.ndarray:
    image = np.full((480, 640, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (40, 300), (600, 460), (120, 90, 70), -1)  # desks
    cv2.rectangle(image, (60, 40), (580, 250), (190, 190, 190), -1)  # board
    cv2.putText(
        image,
        "CLASSROOM",
        (150, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (20, 20, 20),
        3,
        cv2.LINE_AA,
    )
    return image


def test_weights_are_the_pinned_archive():
    assert MIRAGE_WEIGHTS.stat().st_size == 21_611_043


def test_loads_local_weights_and_describes():
    engine = MirageEngine(interval=0)
    insight = engine.analyse(classroom_like_image())

    assert insight.status == "ready", insight.error
    assert isinstance(insight.scene, dict)
    assert insight.timestamp > 0
    assert insight.latency_ms > 0
    assert isinstance(insight.summary, str) and insight.summary

    # Boxes are converted from Mirage's 0-1000 coordinates to the prepared
    # frame (512 px wide, 384 px tall for the 640x480 test image).
    for detection in insight.detections:
        assert 0 <= detection.x1 <= detection.x2 <= 512
        assert 0 <= detection.y1 <= detection.y2 <= 384
        assert detection.label


def test_status_reports_ready_after_load():
    engine = MirageEngine(interval=0)
    engine.load()

    assert engine.status == "ready"
    assert engine.latest.ready


def test_disabled_engine_does_not_sample():
    engine = MirageEngine(enabled=False)

    assert engine.maybe_analyse(classroom_like_image()) is False


def test_missing_weights_are_reported(tmp_path):
    engine = MirageEngine(weights=tmp_path / "nope.cact")

    with pytest.raises(FileNotFoundError):
        engine.load()

    assert not engine.weights_available
