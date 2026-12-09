"""Mirage scene context for the classroom monitor.

Mirage runs on sampled frames only (a few seconds apart) because scene
understanding is slow compared with eye measurement, and it never decides
whether a student is drowsy: Cactus documents that Mirage does not read faces
or actions. It supplies classroom context, visible people and object counts,
plus an optional structured scene label.

The verified API (cactus-compute 4.3.1) is::

    cactus.Mirage(weights="models/v1/cactus/mirage.cact")
    model.describe(image, options={"sections": ["scene", "objects"], ...})
    model.extract(image, {"setting": {"enum": [...]}})

Inference runs on a daemon thread so the webcam loop is never blocked.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import MIRAGE_WEIGHTS
from src.detections import DetectedObject, from_mirage


PERSON_NAMES = {
    "person",
    "people",
    "student",
    "students",
    "human",
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "teacher",
    "lecturer",
}

SCENE_FORM = {
    "setting": {
        "enum": ["classroom", "lecture hall", "office", "laboratory", "other"]
    }
}


@dataclass
class MirageInsight:
    """Latest scene understanding, or the reason there is none."""

    status: str = "not_loaded"
    scene: Dict[str, Any] = field(default_factory=dict)
    setting: Optional[str] = None
    objects: List[Dict[str, Any]] = field(default_factory=list)
    detections: List[DetectedObject] = field(default_factory=list)
    person_count: int = 0
    summary: str = ""
    latency_ms: float = 0.0
    timestamp: float = 0.0
    error: str = ""

    @property
    def ready(self) -> bool:
        return self.status == "ready"


class MirageEngine:
    """Lazy Mirage wrapper with throttled, non-blocking analysis."""

    def __init__(
        self,
        weights: Optional[Path] = None,
        enabled: bool = True,
        interval: float = 8.0,
        conf: float = 0.35,
        max_objects: int = 12,
        max_width: int = 512,
    ):
        self.weights = Path(weights or MIRAGE_WEIGHTS)
        self.enabled = bool(enabled)
        self.interval = float(interval)
        self.conf = float(conf)
        self.max_objects = int(max_objects)
        self.max_width = int(max_width)

        self._model = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._insight = MirageInsight()
        self._last_started = 0.0

    # ------------------------------------------------------------------ state

    @property
    def weights_available(self) -> bool:
        return self.weights.is_file()

    @property
    def status(self) -> str:
        with self._lock:
            return self._insight.status

    @property
    def latest(self) -> MirageInsight:
        with self._lock:
            return MirageInsight(
                status=self._insight.status,
                scene=dict(self._insight.scene),
                setting=self._insight.setting,
                objects=list(self._insight.objects),
                detections=list(self._insight.detections),
                person_count=self._insight.person_count,
                summary=self._insight.summary,
                latency_ms=self._insight.latency_ms,
                timestamp=self._insight.timestamp,
                error=self._insight.error,
            )

    def _set_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self._insight.status = status
            if error:
                self._insight.error = error

    # ------------------------------------------------------------------- load

    def load(self):
        """Load the local ``.cact`` archive once. Raises on failure."""

        if self._model is not None:
            return self._model

        if not self.weights_available:
            raise FileNotFoundError(
                f"Mirage weights not found: {self.weights}. Place mirage.cact in "
                "models/v1/cactus/."
            )

        import cactus

        self._set_status("loading")
        started = time.perf_counter()
        self._model = cactus.Mirage(weights=str(self.weights))
        self._set_status("ready")
        with self._lock:
            self._insight.latency_ms = round((time.perf_counter() - started) * 1000, 1)

        return self._model

    # --------------------------------------------------------------- analysis

    def maybe_analyse(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> bool:
        """Start a background analysis when due; returns True if started."""

        if not self.enabled or not self.weights_available:
            return False

        now = time.time() if now is None else now

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            if now - self._last_started < self.interval:
                return False
            self._last_started = now
            frame = self._prepare(frame_bgr)
            self._insight.status = self._insight.status if self._model else "loading"
            self._thread = threading.Thread(
                target=self._run, args=(frame,), name="mirage", daemon=True
            )
            self._thread.start()

        return True

    def analyse(self, frame_bgr: np.ndarray) -> MirageInsight:
        """Synchronous analysis, used by tests and reports."""

        return self._run(self._prepare(frame_bgr))

    def wait(self, timeout: float = 30.0) -> Optional[MirageInsight]:
        thread = self._thread

        if thread is not None:
            thread.join(timeout)

        return self.latest

    def close(self) -> None:
        thread = self._thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

        self._model = None

    # ---------------------------------------------------------------- internal

    def _prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("empty frame")

        frame = frame_bgr

        if frame.shape[1] > self.max_width:
            scale = self.max_width / float(frame.shape[1])
            frame = cv2.resize(
                frame,
                (self.max_width, int(frame.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )

        return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def _run(self, rgb_frame: np.ndarray) -> MirageInsight:
        started = time.perf_counter()

        try:
            model = self.load()
            raw = model.describe(
                rgb_frame,
                options={
                    "sections": ["scene", "objects"],
                    "fields": ["bbox", "score", "position"],
                    "conf": self.conf,
                    "max_objects": self.max_objects,
                },
            )
            setting = self._setting(model, rgb_frame)

            insight = self._build(
                raw,
                setting,
                (time.perf_counter() - started) * 1000,
                rgb_frame.shape[1],
                rgb_frame.shape[0],
            )

            with self._lock:
                self._insight = insight

            return insight

        except Exception as error:  # keep the live loop alive whatever happens
            failed = MirageInsight(
                status="error",
                error=f"{type(error).__name__}: {error}",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                timestamp=time.time(),
            )

            with self._lock:
                self._insight = failed

            return failed

    def _setting(self, model, rgb_frame: np.ndarray) -> Optional[str]:
        """Structured scene label via the verified form API.

        The engine returns per-label probabilities with ``value`` possibly
        null, so the highest scoring label is used unless one was chosen.
        """

        try:
            result = model.extract(rgb_frame, SCENE_FORM)
        except Exception:
            return None

        field = (result or {}).get("form", {}).get("setting", {})
        value = field.get("value")

        if value:
            return str(value)

        probabilities = field.get("probabilities") or {}
        candidates = {
            label: score
            for label, score in probabilities.items()
            if label != "-" and isinstance(score, (int, float))
        }

        if not candidates:
            return None

        return max(candidates, key=candidates.get)

    def _build(
        self,
        raw: Dict[str, Any],
        setting: Optional[str],
        latency_ms: float,
        frame_width: int = 0,
        frame_height: int = 0,
    ) -> MirageInsight:
        scene = raw.get("scene") or {}
        objects = raw.get("objects") or []
        detections = from_mirage(objects, frame_width, frame_height)

        people = [
            item
            for item in objects
            if str(item.get("name", "")).strip().lower() in PERSON_NAMES
        ]

        names: List[str] = []

        for item in objects:
            name = str(item.get("name", "")).strip()

            if name and name.lower() not in {existing.lower() for existing in names}:
                names.append(name)

        parts = []

        if setting:
            parts.append(f"Setting: {setting}")

        if scene:
            detail = ", ".join(f"{key}: {value}" for key, value in scene.items())
            parts.append(f"Scene: {detail}")

        parts.append(f"People: {len(people)}")
        parts.append(f"Objects: {len(detections)}")

        if names:
            parts.append("Visible: " + ", ".join(names[:8]))

        return MirageInsight(
            status="ready",
            scene=dict(scene),
            setting=setting,
            objects=objects,
            detections=detections,
            person_count=len(people),
            summary=" | ".join(parts),
            latency_ms=round(latency_ms, 1),
            timestamp=time.time(),
        )
