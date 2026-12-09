"""Webcam capture.

A single ``cv2.VideoCapture`` is opened per session and always released, which
matters on macOS where a leaked capture keeps the camera light on and blocks
the next open. Frames are read on demand: the drowsiness loop samples them, so
there is no second thread competing for the device.
"""

from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or returns no frames."""


def preferred_backend() -> int:
    """AVFoundation is the reliable backend for built-in Mac cameras."""

    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION

    return cv2.CAP_ANY


class CameraStream:
    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        backend: Optional[int] = None,
    ):
        self.index = index
        self.width = int(width)
        self.height = int(height)
        self.fps_limit = int(fps)
        self.backend = preferred_backend() if backend is None else backend
        self._capture: Optional[cv2.VideoCapture] = None
        self._last_frame_time: Optional[float] = None
        self._frame_intervals = 0
        self._frame_seconds = 0.0

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> "CameraStream":
        if self.is_open:
            return self

        capture = cv2.VideoCapture(self.index, self.backend)

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Camera {self.index} could not be opened. Check macOS camera "
                "permission for the terminal, and that no other app is using it."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps_limit)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._capture = capture
        self._last_frame_time = None

        return self

    def read(self) -> np.ndarray:
        """Return the next BGR frame; raises :class:`CameraError` on failure."""

        if not self.is_open:
            raise CameraError("Camera is not open.")

        success, frame = self._capture.read()

        if not success or frame is None:
            raise CameraError("Camera returned no frame.")

        now = time.perf_counter()

        if self._last_frame_time is not None:
            self._frame_seconds += now - self._last_frame_time
            self._frame_intervals += 1

        self._last_frame_time = now

        return frame

    @property
    def measured_fps(self) -> float:
        if not self._frame_intervals or self._frame_seconds <= 0:
            return 0.0

        return self._frame_intervals / self._frame_seconds

    @property
    def resolution(self) -> Tuple[int, int]:
        if not self.is_open:
            return 0, 0

        return (
            int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

        self._last_frame_time = None
        self._frame_intervals = 0
        self._frame_seconds = 0.0

    def __enter__(self) -> "CameraStream":
        return self.open()

    def __exit__(self, *_exception) -> None:
        self.release()


def probe_camera(index: int = 0, backend: Optional[int] = None) -> dict:
    """Open the camera briefly and report what was actually delivered."""

    camera = CameraStream(index=index, backend=backend)

    try:
        camera.open()
        frame = camera.read()

        return {
            "available": True,
            "index": index,
            "resolution": (int(frame.shape[1]), int(frame.shape[0])),
            "backend": camera.backend,
            "error": "",
        }
    except CameraError as error:
        return {
            "available": False,
            "index": index,
            "resolution": (0, 0),
            "backend": camera.backend,
            "error": str(error),
        }
    finally:
        camera.release()
