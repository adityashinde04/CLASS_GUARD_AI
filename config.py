"""Configuration and shared paths for the classroom drowsiness monitor.

Settings live in ``configs/drowsiness.yaml`` and are edited from the Settings
page. Anything missing from that file falls back to :class:`DetectionSettings`.
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "v1" / "cactus"
DEFAULT_WEIGHTS = MODEL_DIR / "mirage.cact"
CONFIG_FILE = MODEL_DIR / "config.json"

# The phone detector lives beside the Mirage folder, in models/v1/.
PHONE_MODEL = BASE_DIR / "models" / "v1" / "best.pt"
PHONE_ONNX = BASE_DIR / "models" / "v1" / "best.onnx"

# The Cactus runtime reads ``CACTUS_MIRAGE_WEIGHTS`` (see cactus.agent.fetch),
# so honour it instead of inventing a second override.
MIRAGE_WEIGHTS = Path(os.environ.get("CACTUS_MIRAGE_WEIGHTS", DEFAULT_WEIGHTS))

OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = OUTPUT_DIR / "reports"
DATABASE_PATH = Path(
    os.environ.get("CLASSROOM_DB_PATH", OUTPUT_DIR / "classroom.db")
)

SETTINGS_PATH = BASE_DIR / "configs" / "drowsiness.yaml"

# Student states
ALERT = "ALERT"
DROWSY = "DROWSY"
UNCERTAIN = "UNCERTAIN"
NOT_DETECTED = "NOT DETECTED"
PHONE = "PHONE"

STATES = (ALERT, DROWSY, UNCERTAIN, NOT_DETECTED)

# Green / red / yellow / grey, as required by the dashboard.
STATE_COLORS = {
    ALERT: "#16a34a",
    DROWSY: "#dc2626",
    UNCERTAIN: "#eab308",
    NOT_DETECTED: "#9ca3af",
    PHONE: "#dc2626",
}


def bgr_color(state: str):
    """OpenCV uses BGR; convert a dashboard hex colour for drawing."""

    value = STATE_COLORS.get(state, STATE_COLORS[NOT_DETECTED]).lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))

    return (blue, green, red)


@dataclass
class DetectionSettings:
    """Thresholds and runtime knobs for the drowsiness pipeline."""

    # Eye Aspect Ratio
    ear_threshold: float = 0.21
    ear_smoothing: float = 0.5

    # Time-based state machine (seconds)
    closure_seconds: float = 1.6
    blink_min_seconds: float = 0.05
    blink_max_seconds: float = 0.45
    slow_blink_seconds: float = 0.35
    slow_blink_window: float = 20.0
    slow_blink_count: int = 3
    recovery_seconds: float = 1.0
    drowsy_score_threshold: float = 0.6

    # Face quality
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    max_faces: int = 8
    min_face_size: int = 60

    # Camera
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    process_every_n_frames: int = 1

    # Storage
    log_interval: float = 1.0

    # Mirage (scene context and open-vocabulary object boxes)
    mirage_enabled: bool = True
    mirage_interval: float = 2.0
    mirage_conf: float = 0.25
    mirage_max_objects: int = 20
    mirage_draw_objects: bool = True

    # Phone detection (models/v1/best.pt, single class: phone)
    phone_enabled: bool = True
    phone_conf: float = 0.35
    phone_imgsz: int = 640
    phone_interval: float = 0.5
    phone_alert_hold: float = 3.0

    # Object history
    object_log_interval: float = 3.0

    def merged(self, values: Optional[Dict[str, Any]]) -> "DetectionSettings":
        """Return a copy with ``values`` applied, ignoring unknown keys."""

        settings = copy.deepcopy(self)
        known = {field.name for field in fields(self)}

        for key, value in (values or {}).items():
            if key in known and value is not None:
                setattr(settings, key, value)

        return settings


DEFAULT_SETTINGS = DetectionSettings()


def ensure_directories() -> None:
    for directory in (OUTPUT_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_settings(path: Optional[Path] = None) -> DetectionSettings:
    """Load thresholds from YAML, falling back to the defaults."""

    path = Path(path or SETTINGS_PATH)

    if not path.exists():
        return copy.deepcopy(DEFAULT_SETTINGS)

    try:
        with open(path, "r", encoding="utf-8") as handle:
            values = yaml.safe_load(handle) or {}
    except (yaml.YAMLError, OSError):
        return copy.deepcopy(DEFAULT_SETTINGS)

    if not isinstance(values, dict):
        return copy.deepcopy(DEFAULT_SETTINGS)

    return DEFAULT_SETTINGS.merged(values)


def save_settings(settings: DetectionSettings, path: Optional[Path] = None) -> Path:
    """Persist thresholds so the Settings page survives a restart."""

    path = Path(path or SETTINGS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(settings), handle, sort_keys=True)

    return path


def reset_settings(path: Optional[Path] = None) -> DetectionSettings:
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    save_settings(settings, path)
    return settings


def model_files() -> Dict[str, Dict[str, Any]]:
    """Describe the local Mirage files for the status panels."""

    return {
        "mirage.cact": {
            "path": MIRAGE_WEIGHTS,
            "exists": MIRAGE_WEIGHTS.is_file(),
            "size": MIRAGE_WEIGHTS.stat().st_size if MIRAGE_WEIGHTS.is_file() else 0,
            "required": True,
        },
        "config.json": {
            "path": CONFIG_FILE,
            "exists": CONFIG_FILE.is_file(),
            "size": CONFIG_FILE.stat().st_size if CONFIG_FILE.is_file() else 0,
            "required": False,
        },
    }


ensure_directories()
