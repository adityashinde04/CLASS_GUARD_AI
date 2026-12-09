from copy import deepcopy

from src.config import DEFAULT_CONFIG, _merge


def test_merge_overrides_nested_values():
    merged = _merge(
        DEFAULT_CONFIG,
        {"model": {"confidence": 0.5}, "app": {"version": "2.0.0"}},
    )

    assert merged["model"]["confidence"] == 0.5
    assert merged["model"]["image_size"] == DEFAULT_CONFIG["model"]["image_size"]
    assert merged["app"]["version"] == "2.0.0"
    assert merged["app"]["name"] == DEFAULT_CONFIG["app"]["name"]


def test_merge_does_not_mutate_defaults():
    before = deepcopy(DEFAULT_CONFIG)

    merged = _merge(DEFAULT_CONFIG, {"model": {"path": "custom.pt"}})
    merged["model"]["confidence"] = 0.99

    assert DEFAULT_CONFIG == before
    assert DEFAULT_CONFIG["model"]["path"] == "models/v1/best.pt"


def test_merge_accepts_empty_override():
    assert _merge(DEFAULT_CONFIG, {}) == DEFAULT_CONFIG
    assert _merge(DEFAULT_CONFIG, None) == DEFAULT_CONFIG
