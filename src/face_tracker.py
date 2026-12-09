"""Temporary face tracking so every student keeps their own measurements.

IDs are session-local counters. Nothing here recognises identity: a track is
only "the same box as a moment ago", and it expires shortly after a face
leaves the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


Box = Tuple[float, float, float, float]


def iou(first: Box, second: Box) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""

    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection

    return intersection / union if union > 0 else 0.0


def centre(box: Box) -> Tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def centre_distance(first: Box, second: Box) -> float:
    ax, ay = centre(first)
    bx, by = centre(second)

    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


@dataclass
class Track:
    track_id: int
    bbox: Box
    last_seen: float
    hits: int = 1
    first_seen: float = 0.0


class FaceTracker:
    """Greedy IoU matcher, adequate for a handful of faces in one frame."""

    def __init__(self, iou_threshold: float = 0.3, max_age: float = 1.5):
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")

        self.iou_threshold = iou_threshold
        self.max_age = float(max_age)
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    @property
    def active_ids(self) -> List[int]:
        return sorted(self._tracks)

    def update(self, boxes: Sequence[Box], now: float) -> List[Tuple[int, int]]:
        """Match ``boxes`` to tracks.

        Returns ``(box_index, track_id)`` pairs in the order of ``boxes``.
        """

        self._drop_expired(now)

        available = list(self._tracks.values())
        matches: List[Tuple[int, int]] = []
        unmatched: List[int] = []

        for index, box in enumerate(boxes):
            best: Optional[Track] = None
            best_score = self.iou_threshold

            for track in available:
                score = iou(track.bbox, box)

                if score >= best_score:
                    best, best_score = track, score

            if best is None:
                unmatched.append(index)
            else:
                available.remove(best)
                best.bbox = tuple(float(value) for value in box)
                best.last_seen = now
                best.hits += 1
                matches.append((index, best.track_id))

        for index in unmatched:
            track = Track(
                track_id=self._next_id,
                bbox=tuple(float(value) for value in boxes[index]),
                last_seen=now,
                first_seen=now,
            )
            self._tracks[track.track_id] = track
            self._next_id += 1
            matches.append((index, track.track_id))

        return sorted(matches)

    def _drop_expired(self, now: float) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if now - track.last_seen > self.max_age
        ]

        for track_id in expired:
            del self._tracks[track_id]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
