import cv2
import pytest

from src.camera import CameraError, CameraStream, preferred_backend


def test_backend_is_an_opencv_constant():
    assert isinstance(preferred_backend(), int)
    assert preferred_backend() in (cv2.CAP_ANY, cv2.CAP_AVFOUNDATION)


def test_read_before_open_raises():
    camera = CameraStream(index=99)

    with pytest.raises(CameraError):
        camera.read()

    camera.release()


def test_release_is_safe_when_never_opened():
    camera = CameraStream(index=99)
    camera.release()
    camera.release()

    assert not camera.is_open
    assert camera.measured_fps == 0.0
    assert camera.resolution == (0, 0)


def test_missing_camera_raises_on_open():
    # Index 99 is not a real device; opening must fail cleanly, not crash.
    camera = CameraStream(index=99)

    try:
        with pytest.raises(CameraError):
            camera.open()
    finally:
        camera.release()
