# tests/test_medical_preprocessor.py
# -*- coding: utf-8 -*-
"""
Tests for core/preprocessing/medical_preprocessor.py
"""
import pytest
import numpy as np
from PIL import Image


@pytest.fixture
def dummy_image():
    arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_preprocessor_imports():
    from core.preprocessing import medical_preprocessor
    assert hasattr(medical_preprocessor, "preprocess_medical_image")


def test_preprocess_returns_result(dummy_image):
    from core.preprocessing.medical_preprocessor import (
        preprocess_medical_image, PreprocessResult
    )
    result = preprocess_medical_image(dummy_image)
    assert isinstance(result, PreprocessResult)
    assert hasattr(result, "image")


def test_preprocess_output_shape(dummy_image):
    from core.preprocessing.medical_preprocessor import preprocess_medical_image
    result = preprocess_medical_image(dummy_image)
    img = result.image
    assert img.size == (224, 224) or img.size == (256, 256)


def test_preprocess_handles_grayscale(dummy_image):
    from core.preprocessing.medical_preprocessor import preprocess_medical_image
    gray = dummy_image.convert("L")
    result = preprocess_medical_image(gray)
    assert result is not None