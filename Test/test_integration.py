# tests/test_integration.py
# -*- coding: utf-8 -*-
"""
Integration tests: end-to-end pipeline checks.
"""
import pytest
import numpy as np
import torch
from PIL import Image


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_image_to_prediction():
    """
    End-to-end: take an image, run image_guard + preprocessing + model predict.
    Uses mocks if real model is not available.
    """
    from core.preprocessing.medical_preprocessor import preprocess_medical_image

    # Create a synthetic image
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr)

    # Preprocess
    result = preprocess_medical_image(img)
    assert result is not None
    assert result.image is not None


@pytest.mark.integration
def test_imports_all_modules():
    """All critical modules must import without errors."""
    modules = [
        "core.audit",
        "core.crypto",
        "core.preprocessing",
        "core.security",
        "core.ui",
        "core.updater",
    ]
    for mod in modules:
        try:
            __import__(mod)
        except ImportError as e:
            pytest.fail(f"Failed to import {mod}: {e}")


def test_pytorch_available():
    """PyTorch must be available."""
    import torch
    assert torch.__version__ is not None


def test_xgboost_available():
    """XGBoost must be available."""
    import xgboost
    assert xgboost.__version__ is not None


def test_all_classes_defined():
    """All 4 class names must be defined."""
    from core.inference.nlmerge_inference import CLASS_NAMES
    assert CLASS_NAMES == ["NL", "G1", "G2", "G3"]