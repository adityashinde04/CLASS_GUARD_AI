"""Application configuration loaded from ``configs/app.yaml``."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import yaml


BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "configs" / "app.yaml"


DEFAULT_CONFIG = {
    "app": {
        "name": "AI Phone Detection System",
        "version": "1.0.0",
        "debug": False,
    },
    "model": {
        "path": "models/v1/best.pt",
        "confidence": 0.25,
        "image_size": 640,
    },
    "database": {
        "type": "sqlite",
        "path": "outputs/detections.db",
        "url": "",
    },
    "paths": {
        "outputs": "outputs",
        "annotated": "outputs/annotated",
        "reports": "outputs/reports",
    },
}


def _merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` without mutating it."""

    merged = deepcopy(base)

    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value

    return merged


def load_config() -> dict:
    """Load YAML settings and merge them with defaults."""

    user_config = {}

    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as file:
                user_config = yaml.safe_load(file) or {}
        except (yaml.YAMLError, OSError) as error:
            print(f"Warning: could not read {CONFIG_PATH}: {error}")
            user_config = {}

    if not isinstance(user_config, dict):
        user_config = {}

    return _merge(DEFAULT_CONFIG, user_config)


CONFIG = load_config()


def get_setting(section: str, key: str, default: Any = None) -> Any:
    """Get a setting safely."""

    return CONFIG.get(section, {}).get(key, default)


def get_path(section: str, key: str) -> Optional[Path]:
    """Resolve a configured path relative to the project root."""

    value = get_setting(section, key)

    if not value:
        return None

    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    return path


MODEL_PATH = get_path("model", "path")
DATABASE_PATH = get_path("database", "path")
OUTPUT_DIR = get_path("paths", "outputs")
ANNOTATED_DIR = get_path("paths", "annotated")
REPORT_DIR = get_path("paths", "reports")


# Create runtime directories
for directory in [OUTPUT_DIR, ANNOTATED_DIR, REPORT_DIR]:
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
