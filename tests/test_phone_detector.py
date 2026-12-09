"""Integration tests for the local YOLO phone detector.

These run real inference against ``models/v1/best.pt`` and are skipped only
when the weights or ultralytics are absent. Nothing is stubbed.
"""

import numpy as np
import pytest

from config import PHONE_MODEL
from src.phone_detector import PhoneDetector, PhoneModelMissing

pytestmark = pytest.mark.skipif(
    not PHONE_MODEL.is_file(),
    reason="phone model not installed (models/v1/best.pt)",
)


def test_detector_uses_the_registry_weights():
    # models/v1/registry.json points at best.pt.
    assert PHONE_MODEL.stat().st_size == 19_165_914
    assert PHONE_MODEL.name == "best.pt"


def test_missing_model_raises(tmp_path):
    detector = PhoneDetector(model_path=tmp_path / "missing.pt")

    with pytest.raises(PhoneModelMissing):
        detector.load()

    assert not detector.available


def test_disabled_detector_does_not_load():
    detector = PhoneDetector(enabled=False)

    assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []
    assert not detector.loaded


def test_blank_frame_has_no_phone():
    detector = PhoneDetector(conf=0.35)
    frame = np.full((480, 640, 3), 240, dtype=np.uint8)

    detections = detector.detect(frame)

    assert detections == []
    assert detector.last_latency_ms > 0

    detector.close()
    assert not detector.loaded
