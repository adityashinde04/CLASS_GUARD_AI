
from pathlib import Path

from src.config import CONFIG, MODEL_PATH, DATABASE_PATH, OUTPUT_DIR


def test_config_is_loaded():
    assert isinstance(CONFIG, dict)


def test_model_path_is_defined():
    assert isinstance(MODEL_PATH, Path)


def test_database_path_is_defined():
    assert isinstance(DATABASE_PATH, Path)


def test_output_directory_is_defined():
    assert isinstance(OUTPUT_DIR, Path)


def test_model_confidence_is_valid():
    confidence = CONFIG["model"]["confidence"]

    assert 0 <= confidence <= 1
