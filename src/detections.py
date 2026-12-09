"""Object boxes shared by the Mirage and phone detectors.

Two very different models feed the same UI:

* Mirage describes a frame and returns every object it recognises with a box
  in **0-1000 relative coordinates** (verified against cactus-compute 4.3.1:
  a 512 px wide frame produced ``x2 == 1000``).
* The phone detector (``models/v1/best.pt``) returns pixel boxes for the single
  ``phone`` class.

Both are normalised to :class:`DetectedObject` so one drawing routine and one
database table can hold them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

import cv2
import numpy as np

# The Mirage engine emits boxes in thousandths of the submitted frame, whether
# or not the frame itself is larger than 1000 px.
MIRAGE_BBOX_SCALE = 1000.0

PHONE_SOURCE = "phone"
MIRAGE_SOURCE = "mirage"

PHONE_LABELS = {
    "phone",
    "phones",
    "cell phone",
    "cellphone",
    "cellular phone",
    "mobile phone",
    "smartphone",
    "smart phone",
}

# OpenCV colours are BGR. Phones are red (the alert colour), Mirage objects cyan.
PHONE_COLOR = (40, 40, 235)
MIRAGE_COLOR = (235, 190, 40)
TEXT_COLOR = (255, 255, 255)


def is_phone(label: str) -> bool:
    return str(label).strip().lower() in PHONE_LABELS


@dataclass
class DetectedObject:
    """One object box in pixel coordinates of the current frame."""

    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = MIRAGE_SOURCE
    position: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_phone(self) -> bool:
        return self.source == PHONE_SOURCE or is_phone(self.label)

    def clipped(self, frame_width: int, frame_height: int) -> "DetectedObject":
        x1 = min(max(self.x1, 0.0), float(frame_width))
        y1 = min(max(self.y1, 0.0), float(frame_height))
        x2 = min(max(self.x2, 0.0), float(frame_width))
        y2 = min(max(self.y2, 0.0), float(frame_height))

        return DetectedObject(
            label=self.label,
            score=self.score,
            x1=min(x1, x2),
            y1=min(y1, y2),
            x2=max(x1, x2),
            y2=max(y1, y2),
            source=self.source,
            position=self.position,
        )

    def as_row(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "label": self.label,
            "score": round(float(self.score), 4),
            "x1": round(float(self.x1), 1),
            "y1": round(float(self.y1), 1),
            "x2": round(float(self.x2), 1),
            "y2": round(float(self.y2), 1),
            "position": self.position,
        }


def from_mirage(
    items: Iterable[Dict[str, Any]],
    frame_width: int,
    frame_height: int,
) -> List[DetectedObject]:
    """Convert Mirage ``objects`` entries to pixel boxes."""

    if frame_width <= 0 or frame_height <= 0:
        return []

    detections: List[DetectedObject] = []

    for item in items or []:
        bbox = item.get("bbox")

        if not isinstance(bbox, Sequence) or len(bbox) != 4:
            continue

        label = str(item.get("name") or "").strip()

        if not label:
            continue

        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            continue

        detection = DetectedObject(
            label=label,
            score=score,
            x1=x1 / MIRAGE_BBOX_SCALE * frame_width,
            y1=y1 / MIRAGE_BBOX_SCALE * frame_height,
            x2=x2 / MIRAGE_BBOX_SCALE * frame_width,
            y2=y2 / MIRAGE_BBOX_SCALE * frame_height,
            source=MIRAGE_SOURCE,
            position=str(item.get("position") or ""),
        ).clipped(frame_width, frame_height)

        if detection.area > 1:
            detections.append(detection)

    detections.sort(key=lambda item: item.score, reverse=True)

    return detections


def phone_objects(objects: Iterable[DetectedObject]) -> List[DetectedObject]:
    return [item for item in objects if item.is_phone]


def highest_phone_score(objects: Iterable[DetectedObject]) -> float:
    scores = [item.score for item in objects if item.is_phone]
    return max(scores) if scores else 0.0


def draw_objects(
    canvas: np.ndarray,
    objects: Iterable[DetectedObject],
    max_boxes: int = 30,
) -> np.ndarray:
    """Draw labelled boxes on ``canvas`` (BGR) and return it."""

    if canvas is None or objects is None:
        return canvas

    frame_height, frame_width = canvas.shape[:2]
    ordered = sorted(objects, key=lambda item: item.score, reverse=True)[:max_boxes]
    # Draw low scores first so the strongest boxes end up on top.
    ordered = list(reversed(ordered))

    for item in ordered:
        box = item.clipped(frame_width, frame_height)

        if box.area <= 1:
            continue

        colour = PHONE_COLOR if item.is_phone else MIRAGE_COLOR
        thickness = 3 if item.is_phone else 1
        top_left = (int(box.x1), int(box.y1))
        bottom_right = (int(box.x2), int(box.y2))

        cv2.rectangle(canvas, top_left, bottom_right, colour, thickness)

        label = f"{item.label} {item.score:.2f}"

        if item.position:
            label += f" · {item.position}"

        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        text_top = max(0, int(box.y1) - text_height - 8)

        cv2.rectangle(
            canvas,
            (int(box.x1), text_top),
            (int(box.x1) + text_width + 8, text_top + text_height + 7),
            colour,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (int(box.x1) + 4, text_top + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

    return canvas
