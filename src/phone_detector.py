"""Phone detection with the local YOLO model at ``models/v1/best.pt``.

The model in this repository is trained on a single class, ``phone``
(``models/v1/registry.json``: mAP50 0.733, precision 0.862, recall 0.649),
so it answers exactly one question: is a phone visible, and where?

Ultralytics is imported lazily so pages and tests that do not need the detector
still work without torch. Inference is serialised with a lock because a
``YOLO`` instance is not safe to call from several threads at once.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from config import PHONE_MODEL
from src.detections import PHONE_SOURCE, DetectedObject, is_phone


class PhoneModelMissing(FileNotFoundError):
    """Raised when ``best.pt`` is not on disk."""


class PhoneDetector:
    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf: float = 0.35,
        imgsz: int = 640,
        enabled: bool = True,
        max_detections: int = 20,
    ):
        self.model_path = Path(model_path or PHONE_MODEL)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.enabled = bool(enabled)
        self.max_detections = int(max_detections)

        self._model: Any = None
        self._lock = threading.Lock()
        self.last_latency_ms = 0.0
        self.last_error = ""

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        """Load the YOLO weights once. Raises :class:`PhoneModelMissing`."""

        if self._model is not None:
            return self._model

        if not self.available:
            raise PhoneModelMissing(
                f"Phone model not found: {self.model_path}. "
                "Place best.pt in models/v1/."
            )

        from ultralytics import YOLO

        self._model = YOLO(str(self.model_path))

        return self._model

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: Optional[float] = None,
    ) -> List[DetectedObject]:
        """Return phone boxes in pixel coordinates; never invents detections."""

        if not self.enabled or frame_bgr is None or frame_bgr.size == 0:
            return []

        model = self.load()
        threshold = self.conf if conf is None else float(conf)
        threshold = min(max(threshold, 0.0), 1.0)

        started = time.perf_counter()

        try:
            with self._lock:
                result = model.predict(
                    source=frame_bgr,
                    conf=threshold,
                    imgsz=self.imgsz,
                    max_det=self.max_detections,
                    verbose=False,
                )[0]
        finally:
            self.last_latency_ms = round((time.perf_counter() - started) * 1000, 1)

        names = getattr(result, "names", None) or {}
        boxes = getattr(result, "boxes", None)
        frame_height, frame_width = frame_bgr.shape[:2]

        detections: List[DetectedObject] = []

        if boxes is None:
            return detections

        for box in boxes:
            class_id = int(box.cls[0].item())
            label = _class_name(names, class_id)

            if not is_phone(label):
                continue

            score = float(box.conf[0].item())
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())

            detections.append(
                DetectedObject(
                    label=label,
                    score=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    source=PHONE_SOURCE,
                ).clipped(frame_width, frame_height)
            )

        detections.sort(key=lambda item: item.score, reverse=True)

        return detections

    def close(self) -> None:
        with self._lock:
            self._model = None


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    try:
        return str(names[class_id])
    except (IndexError, TypeError, KeyError):
        return str(class_id)
