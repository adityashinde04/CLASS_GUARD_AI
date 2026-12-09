"""MediaPipe Face Mesh eye landmarks.

Only the visible eye contour is used. A normal webcam cannot image the retina,
so nothing here reads or claims to read it: the measurements are eyelid
geometry from 2D landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


# Six-point eye contours (MediaPipe Face Mesh / FACEMESH_LEFT_EYE ordering).
# Person's right eye (left side of the image).
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
# Person's left eye (right side of the image).
LEFT_EYE = (362, 385, 387, 263, 373, 380)

# Full contours, for drawing the eyelid outline.
LEFT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_CONTOUR = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)

# Iris landmarks exist only when FaceMesh is created with refine_landmarks.
RIGHT_IRIS = (474, 475, 476, 477)
LEFT_IRIS = (469, 470, 471, 472)

REQUIRED_LANDMARKS = max(RIGHT_EYE + LEFT_EYE) + 1


@dataclass
class EyeLandmarks:
    """Pixel-space eye points for one face."""

    right: np.ndarray
    left: np.ndarray
    right_contour: np.ndarray
    left_contour: np.ndarray

    @property
    def usable(self) -> bool:
        return self.right.shape == (6, 2) and self.left.shape == (6, 2)


def to_pixels(landmarks: Sequence, width: int, height: int) -> np.ndarray:
    """Convert normalised MediaPipe landmarks to an ``(n, 2)`` pixel array."""

    return np.array(
        [[point.x * width, point.y * height] for point in landmarks],
        dtype=np.float64,
    )


def _select(points: np.ndarray, indices: Sequence[int]) -> Optional[np.ndarray]:
    if points.shape[0] <= max(indices):
        return None

    return points[list(indices), :2]


def extract_eyes(points: np.ndarray) -> Optional[EyeLandmarks]:
    """Select the eye contours from a pixel landmark array.

    Returns ``None`` when the mesh is too small to contain the eye indices,
    which is how a partially constructed mesh or a very distant face shows up.
    """

    if points is None:
        return None

    points = np.asarray(points)

    if points.ndim != 2 or points.shape[0] < REQUIRED_LANDMARKS:
        return None

    right = _select(points, RIGHT_EYE)
    left = _select(points, LEFT_EYE)

    if right is None or left is None:
        return None

    if not (np.all(np.isfinite(right)) and np.all(np.isfinite(left))):
        return None

    right_contour = _select(points, LEFT_EYE_CONTOUR)
    left_contour = _select(points, RIGHT_EYE_CONTOUR)

    return EyeLandmarks(
        right=right,
        left=left,
        right_contour=right_contour if right_contour is not None else right,
        left_contour=left_contour if left_contour is not None else left,
    )


def face_bbox(points: np.ndarray, padding: float = 0.02):
    """Tight bounding box around the mesh, in pixels."""

    xs, ys = points[:, 0], points[:, 1]

    width = float(xs.max() - xs.min())
    height = float(ys.max() - ys.min())
    pad_x, pad_y = width * padding, height * padding

    return (
        float(xs.min() - pad_x),
        float(ys.min() - pad_y),
        float(xs.max() + pad_x),
        float(ys.max() + pad_y),
    )


def eye_openness_hint(points: np.ndarray) -> Optional[float]:
    """Rough eyelid gap in pixels relative to face height.

    Used only to decide whether the eye is too small or too occluded to trust,
    never as a replacement for EAR.
    """

    if points is None or points.shape[0] < REQUIRED_LANDMARKS:
        return None

    face_height = float(np.ptp(points[:, 1]))

    if face_height <= 0:
        return None

    right = _select(points, RIGHT_EYE)
    left = _select(points, LEFT_EYE)

    if right is None or left is None:
        return None

    gap = (
        float(np.linalg.norm(right[1] - right[5]))
        + float(np.linalg.norm(right[2] - right[4]))
        + float(np.linalg.norm(left[1] - left[5]))
        + float(np.linalg.norm(left[2] - left[4]))
    ) / 4.0

    return gap / face_height
