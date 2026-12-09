"""Eye Aspect Ratio (EAR) maths.

EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

The six points are the classic eye contour ordering: corners first, then the
upper and lower lid pairs. Both eyes are measured independently because one
side can be occluded, winking, or badly lit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import math

import numpy as np


Point = Sequence[float]


def distance(first: Point, second: Point) -> float:
    return math.hypot(
        float(first[0]) - float(second[0]),
        float(first[1]) - float(second[1]),
    )


def eye_aspect_ratio(points: Optional[Sequence[Point]]) -> Optional[float]:
    """Return EAR for six eye points, or ``None`` when it is not measurable."""

    if points is None:
        return None

    try:
        if len(points) != 6:
            raise ValueError("eye_aspect_ratio expects exactly 6 points")
    except TypeError:
        return None

    horizontal = distance(points[0], points[3])

    if horizontal <= 1e-6:
        return None

    vertical = distance(points[1], points[5]) + distance(points[2], points[4])

    return vertical / (2.0 * horizontal)


@dataclass
class EyeAspect:
    """Per-face EAR measurement."""

    left: Optional[float]
    right: Optional[float]
    average: Optional[float]

    @property
    def valid(self) -> bool:
        return self.average is not None


def measure(points: Optional[np.ndarray]) -> Optional[float]:
    """EAR from an ``(n, 2)`` landmark array, or ``None`` if unusable."""

    if points is None:
        return None

    array = np.asarray(points)

    if array.ndim != 2 or array.shape[0] != 6 or array.shape[1] < 2:
        return None

    if not np.all(np.isfinite(array[:, :2])):
        return None

    return eye_aspect_ratio(array[:, :2].tolist())


def combine(left: Optional[float], right: Optional[float]) -> EyeAspect:
    """Average the eyes that were measured; keep the sides separate too."""

    values = [value for value in (left, right) if value is not None]
    average = float(sum(values) / len(values)) if values else None

    return EyeAspect(left=left, right=right, average=average)


def is_closed(ear: Optional[float], threshold: float) -> bool:
    return ear is not None and ear < threshold


def eye_box(points: Sequence[Point]) -> Tuple[int, int, int, int]:
    """Bounding box of an eye contour, used for drawing labels."""

    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]

    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
