"""Time-based drowsiness state machine, one instance per tracked face.

Rules implemented here:

* ALERT - eyes open, no prolonged closure, no run of slow blinks.
* DROWSY - eyes closed longer than ``closure_seconds``, repeated slow blinks,
  or a drowsiness score above the threshold. A single blink can never produce
  DROWSY: the closure timer and the score both stay far below their limits.
* UNCERTAIN - the face is present but the eyes could not be measured.
* NOT DETECTED - no face at all; handled by the pipeline, not per face.

Everything is timestamp-based, so the result does not depend on the camera's
frame rate. Measurements are never shared between faces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from config import ALERT, DROWSY, UNCERTAIN, DetectionSettings


SCORE_CLOSURE_WEIGHT = 0.7
SCORE_BLINK_WEIGHT = 0.3


@dataclass
class FaceState:
    """Snapshot of one face's eye state and timers."""

    track_id: int
    state: str
    ear_left: Optional[float] = None
    ear_right: Optional[float] = None
    ear: Optional[float] = None
    smoothed_ear: Optional[float] = None
    closure_seconds: float = 0.0
    consecutive_closed: int = 0
    blinks: int = 0
    slow_blinks: int = 0
    score: float = 0.0
    confidence: Optional[float] = None
    reason: str = ""

    @property
    def is_drowsy(self) -> bool:
        return self.state == DROWSY

    def to_row(self) -> Dict[str, object]:
        return {
            "track_id": self.track_id,
            "state": self.state,
            "ear_left": self.ear_left,
            "ear_right": self.ear_right,
            "ear": self.ear,
            "closure_seconds": self.closure_seconds,
            "blinks": self.blinks,
            "slow_blinks": self.slow_blinks,
            "drowsiness_score": self.score,
        }


@dataclass
class _Internal:
    smoothed_ear: Optional[float] = None
    closed_since: Optional[float] = None
    closure_seconds: float = 0.0
    consecutive_closed: int = 0
    blinks: int = 0
    slow_blink_times: List[float] = field(default_factory=list)
    last_drowsy_at: Optional[float] = None
    last_update: Optional[float] = None


class DrowsinessDetector:
    def __init__(self, settings: Optional[DetectionSettings] = None):
        self.settings = settings or DetectionSettings()
        self._faces: Dict[int, _Internal] = {}

    def reset(self) -> None:
        self._faces.clear()

    def prune(self, active_ids: Sequence[int]) -> None:
        """Drop state for tracks that are no longer visible."""

        active = set(active_ids)

        for track_id in [key for key in self._faces if key not in active]:
            del self._faces[track_id]

    def update(
        self,
        track_id: int,
        ear_left: Optional[float],
        ear_right: Optional[float],
        now: float,
        confidence: Optional[float] = None,
    ) -> FaceState:
        """Advance one face by one observation."""

        settings = self.settings
        internal = self._faces.setdefault(track_id, _Internal())

        values = [value for value in (ear_left, ear_right) if value is not None]

        if not values:
            return self.mark_uncertain(track_id, now, reason="eyes not measurable")

        ear = float(sum(values) / len(values))

        alpha = min(max(float(settings.ear_smoothing), 0.05), 1.0)

        if internal.smoothed_ear is None:
            internal.smoothed_ear = ear
        else:
            internal.smoothed_ear = alpha * ear + (1.0 - alpha) * internal.smoothed_ear

        smoothed = internal.smoothed_ear
        closed = smoothed < float(settings.ear_threshold)

        if closed:
            if internal.closed_since is None:
                internal.closed_since = now
            internal.closure_seconds = max(0.0, now - internal.closed_since)
            internal.consecutive_closed += 1
        else:
            if internal.closed_since is not None:
                duration = max(0.0, now - internal.closed_since)

                if settings.blink_min_seconds <= duration <= settings.blink_max_seconds:
                    internal.blinks += 1

                    if duration >= settings.slow_blink_seconds:
                        internal.slow_blink_times.append(now)

            internal.closed_since = None
            internal.closure_seconds = 0.0
            internal.consecutive_closed = 0

        self._expire_slow_blinks(internal, now, settings.slow_blink_window)

        slow_blinks = len(internal.slow_blink_times)
        score = self._score(internal, slow_blinks, settings)

        state = self._state(internal, slow_blinks, score, now, settings)
        internal.last_update = now

        return FaceState(
            track_id=track_id,
            state=state,
            ear_left=ear_left,
            ear_right=ear_right,
            ear=ear,
            smoothed_ear=smoothed,
            closure_seconds=internal.closure_seconds,
            consecutive_closed=internal.consecutive_closed,
            blinks=internal.blinks,
            slow_blinks=slow_blinks,
            score=score,
            confidence=confidence,
        )

    def mark_uncertain(
        self,
        track_id: int,
        now: float,
        reason: str = "eyes not measurable",
    ) -> FaceState:
        """A visible face whose eyes cannot be trusted.

        The closure timer is cleared: an unmeasurable eye must never be read as
        a long closure, which would otherwise create false DROWSY results when
        someone simply turns their head.
        """

        internal = self._faces.setdefault(track_id, _Internal())
        internal.closed_since = None
        internal.closure_seconds = 0.0
        internal.consecutive_closed = 0
        internal.last_update = now

        return FaceState(
            track_id=track_id,
            state=UNCERTAIN,
            smoothed_ear=internal.smoothed_ear,
            blinks=internal.blinks,
            slow_blinks=len(internal.slow_blink_times),
            reason=reason,
        )

    def _score(
        self,
        internal: _Internal,
        slow_blinks: int,
        settings: DetectionSettings,
    ) -> float:
        closure_component = min(
            1.0, internal.closure_seconds / max(settings.closure_seconds, 1e-6)
        )
        blink_component = min(1.0, slow_blinks / max(settings.slow_blink_count, 1))

        return round(
            SCORE_CLOSURE_WEIGHT * closure_component + SCORE_BLINK_WEIGHT * blink_component,
            3,
        )

    def _state(
        self,
        internal: _Internal,
        slow_blinks: int,
        score: float,
        now: float,
        settings: DetectionSettings,
    ) -> str:
        prolonged = internal.closure_seconds >= settings.closure_seconds
        repeated_slow = slow_blinks >= settings.slow_blink_count
        scored = score >= settings.drowsy_score_threshold

        if prolonged or repeated_slow or scored:
            internal.last_drowsy_at = now
            return DROWSY

        if internal.last_drowsy_at is not None:
            if now - internal.last_drowsy_at < settings.recovery_seconds:
                return DROWSY

        return ALERT

    @staticmethod
    def _expire_slow_blinks(internal: _Internal, now: float, window: float) -> None:
        cutoff = now - max(window, 0.0)
        internal.slow_blink_times = [
            moment for moment in internal.slow_blink_times if moment >= cutoff
        ]
