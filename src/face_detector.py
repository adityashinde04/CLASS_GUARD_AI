"""MediaPipe Face Mesh face detection.

MediaPipe does not expose a per-face confidence score for Face Mesh, so
``confidence`` stays ``None`` rather than inventing one. The presence and
completeness of the mesh is the signal used for the UNCERTAIN state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.eye_landmarks import face_bbox, to_pixels


@dataclass
class FaceObservation:
    bbox: Tuple[float, float, float, float]
    landmarks: np.ndarray
    confidence: Optional[float] = None

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def size(self) -> float:
        return min(self.width, self.height)


class FaceDetector:
    """Thin wrapper around ``mediapipe.solutions.face_mesh.FaceMesh``."""

    def __init__(
        self,
        max_faces: int = 8,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        refine_landmarks: bool = True,
    ):
        self.max_faces = int(max_faces)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.refine_landmarks = bool(refine_landmarks)
        self._mesh = None

    def _load(self):
        if self._mesh is not None:
            return self._mesh

        try:
            import mediapipe as mp
        except ImportError as error:  # pragma: no cover - environment specific
            raise ImportError(
                "MediaPipe is required for eye landmarks. "
                "Install it with: pip install mediapipe==0.10.21"
            ) from error

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=self.max_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        return self._mesh

    def detect(self, frame_bgr: np.ndarray) -> List[FaceObservation]:
        """Return one observation per face in the frame."""

        if frame_bgr is None or frame_bgr.size == 0:
            return []

        mesh = self._load()
        height, width = frame_bgr.shape[:2]

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        results = mesh.process(rgb)

        if not results.multi_face_landmarks:
            return []

        observations: List[FaceObservation] = []

        for face_landmarks in results.multi_face_landmarks:
            points = to_pixels(face_landmarks.landmark, width, height)
            observations.append(
                FaceObservation(
                    bbox=face_bbox(points),
                    landmarks=points,
                    confidence=None,
                )
            )

        return observations

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()
            self._mesh = None

    def __enter__(self) -> "FaceDetector":
        self._load()
        return self

    def __exit__(self, *_exception) -> None:
        self.close()
