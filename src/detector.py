"""YOLO-based mobile phone detector."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from src.config import CONFIG, MODEL_PATH


# ==========================================
# DETECTION SCHEMAS
# ==========================================

@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    detections: List[Detection]
    total: int
    average_confidence: float
    annotated_image: Optional[np.ndarray] = None

    @property
    def has_detections(self) -> bool:
        return self.total > 0

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "average_confidence": self.average_confidence,
            "detections": [d.to_dict() for d in self.detections],
        }

    def save_annotated(self, path) -> Optional[Path]:
        """Write the annotated image to disk and return its path."""

        if self.annotated_image is None:
            return None

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.annotated_image).save(path)

        return path


# ==========================================
# YOLO DETECTOR
# ==========================================

class PhoneDetector:

    def __init__(
        self,
        model_path=None,
        confidence=None,
        image_size=None,
        model=None,
    ):

        self.model_path = Path(model_path or MODEL_PATH)

        self.confidence = float(
            confidence
            if confidence is not None
            else CONFIG["model"]["confidence"]
        )

        self.image_size = int(
            image_size
            if image_size is not None
            else CONFIG["model"]["image_size"]
        )

        self.model = model if model is not None else self._load_model()

    def _load_model(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {self.model_path}. "
                "Place a trained best.pt file in models/v1/."
            )

        # Imported lazily so the module (and its tests) work without
        # the heavy ultralytics/torch stack installed.
        from ultralytics import YOLO

        return YOLO(str(self.model_path))

    def predict(self, image, confidence=None) -> DetectionResult:
        """Run detection on a PIL image, NumPy array or image path."""

        threshold = float(
            confidence if confidence is not None else self.confidence
        )
        threshold = min(max(threshold, 0.0), 1.0)

        results = self.model.predict(
            source=image,
            conf=threshold,
            imgsz=self.image_size,
            verbose=False,
        )

        result = results[0]

        detections = []
        scores = []

        boxes = getattr(result, "boxes", None)

        if boxes is not None:

            for box in boxes:

                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=self._class_name(result, class_id),
                        confidence=score,
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                    )
                )

                scores.append(score)

        average_confidence = (
            sum(scores) / len(scores) if scores else 0.0
        )

        # ``result.plot()`` returns a BGR NumPy array; convert to RGB.
        annotated_image = None

        try:
            plot = result.plot()
            annotated_image = np.ascontiguousarray(plot[:, :, ::-1])
        except Exception:
            annotated_image = None

        return DetectionResult(
            detections=detections,
            total=len(detections),
            average_confidence=average_confidence,
            annotated_image=annotated_image,
        )

    @staticmethod
    def _class_name(result, class_id: int) -> str:

        names = getattr(result, "names", None) or {}

        if isinstance(names, dict):
            return str(names.get(class_id, class_id))

        try:
            return str(names[class_id])
        except (IndexError, TypeError):
            return str(class_id)

    def predict_image(self, image, confidence=None) -> DetectionResult:
        """Accept a PIL image or image path."""

        return self.predict(image, confidence)

    def predict_video_frame(self, frame, confidence=None) -> DetectionResult:
        """Accept an OpenCV (BGR) video frame."""

        return self.predict(frame, confidence)
