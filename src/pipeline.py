"""Per-frame pipeline: faces -> eyes -> EAR -> drowsiness -> annotation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from config import (
    ALERT,
    DROWSY,
    NOT_DETECTED,
    STATE_COLORS,
    UNCERTAIN,
    DetectionSettings,
    bgr_color,
)
from src.detections import DetectedObject, draw_objects, highest_phone_score
from src.drowsiness_detector import DrowsinessDetector, FaceState
from src.ear_calculator import combine, measure
from src.eye_landmarks import extract_eyes
from src.face_tracker import FaceTracker


@dataclass
class FrameAnalysis:
    faces: List[FaceState] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None
    face_count: int = 0
    alert: int = 0
    drowsy: int = 0
    uncertain: int = 0
    fps: float = 0.0
    inference_ms: float = 0.0
    state: str = NOT_DETECTED
    phones: List[DetectedObject] = field(default_factory=list)
    objects: List[DetectedObject] = field(default_factory=list)
    phone_count: int = 0
    phone_alert: bool = False
    phone_score: float = 0.0
    object_count: int = 0

    @property
    def no_face(self) -> bool:
        return self.face_count == 0


class ClassroomPipeline:
    """Stateful per-session pipeline. One instance per camera session."""

    def __init__(
        self,
        detector=None,
        settings: Optional[DetectionSettings] = None,
        tracker: Optional[FaceTracker] = None,
        drowsiness: Optional[DrowsinessDetector] = None,
    ):
        self.settings = settings or DetectionSettings()
        self.detector = detector or self._default_detector()
        self.tracker = tracker or FaceTracker()
        self.drowsiness = drowsiness or DrowsinessDetector(self.settings)
        self._last_frame_at: Optional[float] = None
        self._fps = 0.0

    def _default_detector(self):
        from src.face_detector import FaceDetector

        return FaceDetector(
            max_faces=self.settings.max_faces,
            min_detection_confidence=self.settings.min_detection_confidence,
            min_tracking_confidence=self.settings.min_tracking_confidence,
        )

    def process(
        self,
        frame_bgr: np.ndarray,
        now: Optional[float] = None,
        phones: Optional[List[DetectedObject]] = None,
        objects: Optional[List[DetectedObject]] = None,
    ) -> FrameAnalysis:
        started = time.perf_counter()
        now = time.monotonic() if now is None else now
        phones = list(phones or [])
        objects = list(objects or [])

        observations = self.detector.detect(frame_bgr)
        matched = self.tracker.update([face.bbox for face in observations], now)

        faces: List[FaceState] = []

        for index, track_id in matched:
            observation = observations[index]
            eyes = extract_eyes(observation.landmarks)

            if eyes is None or observation.size < self.settings.min_face_size:
                faces.append(
                    self.drowsiness.mark_uncertain(
                        track_id,
                        now,
                        reason="face too small or eyes occluded",
                    )
                )
                continue

            face_state = self.drowsiness.update(
                track_id,
                measure(eyes.right),
                measure(eyes.left),
                now,
                confidence=observation.confidence,
            )

            if observation.confidence is not None:
                face_state.confidence = observation.confidence

            faces.append(face_state)

        self.drowsiness.prune(self.tracker.active_ids)

        self._update_fps(now)

        analysis = FrameAnalysis(
            faces=faces,
            face_count=len(faces),
            alert=sum(1 for face in faces if face.state == ALERT),
            drowsy=sum(1 for face in faces if face.state == DROWSY),
            uncertain=sum(1 for face in faces if face.state == UNCERTAIN),
            fps=round(self._fps, 1),
            inference_ms=round((time.perf_counter() - started) * 1000, 1),
            state=self._frame_state(faces),
            phones=phones,
            objects=objects,
            phone_count=len(phones),
            phone_alert=bool(phones),
            phone_score=highest_phone_score(phones),
            object_count=len(objects),
        )

        analysis.annotated = self.annotate(
            frame_bgr, observations, faces, phones=phones, objects=objects
        )

        return analysis

    def _frame_state(self, faces: List[FaceState]) -> str:
        if not faces:
            return NOT_DETECTED
        if any(face.state == DROWSY for face in faces):
            return DROWSY
        if all(face.state == UNCERTAIN for face in faces):
            return UNCERTAIN
        return ALERT

    def _update_fps(self, now: float) -> None:
        if self._last_frame_at is not None:
            delta = now - self._last_frame_at

            if delta > 0:
                instant = 1.0 / delta
                self._fps = instant if self._fps == 0 else 0.8 * self._fps + 0.2 * instant

        self._last_frame_at = now

    def annotate(
        self,
        frame_bgr,
        observations,
        faces: List[FaceState],
        phones: Optional[List[DetectedObject]] = None,
        objects: Optional[List[DetectedObject]] = None,
    ):
        canvas = frame_bgr.copy()

        for observation, face in zip(observations, faces):
            colour = bgr_color(face.state)
            x1, y1, x2, y2 = (int(value) for value in observation.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)

            label = f"ID {face.track_id}  {face.state}"
            if face.ear is not None:
                label += f"  EAR {face.ear:.2f}"

            if face.closure_seconds >= 0.2:
                label += f"  {face.closure_seconds:.1f}s"

            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            top = max(0, y1 - text_height - 10)
            cv2.rectangle(
                canvas,
                (x1, top),
                (x1 + text_width + 10, top + text_height + 8),
                colour,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            eyes = extract_eyes(observation.landmarks)

            if eyes is not None:
                for contour in (eyes.right_contour, eyes.left_contour):
                    points = np.asarray(contour, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(canvas, [points], True, (0, 210, 255), 1)

        # Mirage boxes first (thin, cyan), phones last so they stay on top.
        if objects:
            draw_objects(canvas, objects)

        if phones:
            draw_objects(canvas, phones)

        if not faces:
            cv2.putText(
                canvas,
                "NO FACE DETECTED",
                (16, canvas.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                bgr_color(NOT_DETECTED),
                2,
                cv2.LINE_AA,
            )

        return canvas

    def reset(self) -> None:
        self.tracker.reset()
        self.drowsiness.reset()
        self._last_frame_at = None
        self._fps = 0.0

    def close(self) -> None:
        closer = getattr(self.detector, "close", None)

        if callable(closer):
            closer()


def state_colour(state: str) -> str:
    return STATE_COLORS.get(state, STATE_COLORS[NOT_DETECTED])
