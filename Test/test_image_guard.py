# tests/test_image_guard.py
# -*- coding: utf-8 -*-
"""
Tests for core/security/image_guard.py
"""
import pytest
import numpy as np
from PIL import Image


@pytest.fixture
def dummy_ultrasound():
    """Realistic liver ultrasound-like image."""
    arr = np.random.randint(0, 100, (224, 224, 3), dtype=np.uint8)
    arr[60:160, 60:160] = np.random.randint(100, 220, (100, 100, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def dummy_selfie():
    """Selfie-like image (bright, colorful)."""
    arr = np.random.randint(150, 255, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_image_guard_imports():
    """Ensure the module imports correctly."""
    from core.security import image_guard
    assert hasattr(image_guard, "analyze_image")
    assert hasattr(image_guard, "is_confident_result")


def test_analyze_image_returns_dict(dummy_ultrasound):
    from core.security.image_guard import analyze_image
    result = analyze_image(dummy_ultrasound)
    assert isinstance(result, dict)
    # Must have at least the liver_score key
    assert "liver_score" in result or "is_liver" in result


def test_analyze_image_handles_selfie(dummy_selfie):
    from core.security.image_guard import analyze_image
    result = analyze_image(dummy_selfie)
    assert isinstance(result, dict)


def test_is_confident_result_high_score():
    from core.security.image_guard import is_confident_result
    result = is_confident_result({
        "liver_score": 0.95,
        "model_confidence": 0.90,
    })
    assert isinstance(result, bool)
    assert result is True


def test_is_confident_result_low_score():
    from core.security.image_guard import is_confident_result
    result = is_confident_result({
        "liver_score": 0.10,
        "model_confidence": 0.20,
    })
    assert isinstance(result, bool)
    assert result is False


def test_analyze_image_handles_grayscale(dummy_ultrasound):
    from core.security.image_guard import analyze_image
    gray = dummy_ultrasound.convert("L").convert("RGB")
    result = analyze_image(gray)
    assert isinstance(result, dict)