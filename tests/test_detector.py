import numpy as np
import pytest

from src.detector import Detection, DetectionResult, PhoneDetector


class FakeValue:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def tolist(self):
        return self.value


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return FakeValue(self.values[index])


class FakeBox:
    def __init__(self, class_id, confidence, xyxy):
        self.cls = FakeTensor([class_id])
        self.conf = FakeTensor([confidence])
        self.xyxy = FakeTensor([xyxy])


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes
        self.names = {0: "phone"}

    def plot(self):
        # 3-channel BGR frame, as returned by ultralytics.
        return np.zeros((10, 10, 3), dtype=np.uint8)


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = []

    def predict(self, source, conf, imgsz, verbose):
        self.calls.append({"conf": conf, "imgsz": imgsz})
        return [FakeResult(self.boxes)]


def make_detector(boxes):
    model = FakeModel(boxes)
    detector = PhoneDetector(model=model, confidence=0.4, image_size=320)
    return detector, model


def test_detection_to_dict():
    detection = Detection(0, "phone", 0.9, 1.0, 2.0, 3.0, 4.0)

    assert detection.to_dict() == {
        "class_id": 0,
        "class_name": "phone",
        "confidence": 0.9,
        "x1": 1.0,
        "y1": 2.0,
        "x2": 3.0,
        "y2": 4.0,
    }


def test_result_to_dict_and_has_detections():
    detection = Detection(0, "phone", 0.8, 1.0, 2.0, 3.0, 4.0)
    result = DetectionResult([detection], 1, 0.8)

    assert result.has_detections is True
    assert result.to_dict()["detections"][0]["class_name"] == "phone"


def test_predict_parses_boxes():
    detector, model = make_detector(
        [FakeBox(0, 0.9, [10.0, 20.0, 30.0, 40.0])]
    )

    result = detector.predict(np.zeros((10, 10, 3), dtype=np.uint8))

    assert result.total == 1
    assert result.average_confidence == pytest.approx(0.9)
    assert result.detections[0].class_name == "phone"
    assert result.detections[0].x2 == 30.0
    assert result.annotated_image.shape == (10, 10, 3)
    # Defaults from the constructor are forwarded to YOLO.
    assert model.calls[0] == {"conf": 0.4, "imgsz": 320}


def test_predict_uses_per_call_confidence_and_clamps_it():
    detector, model = make_detector([])

    detector.predict([], confidence=2.0)

    assert model.calls[0]["conf"] == 1.0


def test_predict_without_boxes():
    detector, _ = make_detector(None)

    result = detector.predict(np.zeros((10, 10, 3), dtype=np.uint8))

    assert result.total == 0
    assert result.average_confidence == 0.0
    assert result.has_detections is False


def test_save_annotated_image(tmp_path):
    detector, _ = make_detector([])

    result = detector.predict(np.zeros((10, 10, 3), dtype=np.uint8))
    output = result.save_annotated(tmp_path / "nested" / "annotated.png")

    assert output.exists()
    assert output.stat().st_size > 0


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PhoneDetector(model_path=tmp_path / "missing.pt")
