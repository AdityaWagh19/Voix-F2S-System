"""Tests for the adapter-specific calibration builder's face exclusion."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "training"
    / "build_adapter_style_calibration.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "build_adapter_style_calibration_under_test", _SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


LABELS = [
    "C1_01_young_female_Zendaya",
    "C1_03_adult_female_Sandra_Bullock",
    "C2_08_south_asian_female_Priyanka_Chopra",
    "C2_15_latino_male_Pedro_Pascal",
]


def test_exclusion_resolves_full_labels_and_id_prefixes():
    module = _load_module()
    excluded = module._excluded_labels(
        LABELS, ["C1_03_adult_female_Sandra_Bullock", "C2_15"]
    )
    assert excluded == {
        "C1_03_adult_female_Sandra_Bullock",
        "C2_15_latino_male_Pedro_Pascal",
    }


def test_exclusion_requires_an_underscore_boundary():
    module = _load_module()
    # ``C1_0`` is a prefix of the string but not an ID prefix; it must not match.
    with pytest.raises(ValueError, match="matched no face labels"):
        module._excluded_labels(LABELS, ["C1_0"])


def test_exclusion_rejects_unmatched_tokens():
    module = _load_module()
    with pytest.raises(ValueError, match="C9_99"):
        module._excluded_labels(LABELS, ["C9_99"])


def test_exclusion_is_empty_without_tokens():
    module = _load_module()
    assert module._excluded_labels(LABELS, []) == set()
