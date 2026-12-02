# tests/conftest.py
# -*- coding: utf-8 -*-
"""
Global pytest fixtures for the Liver AI Pipeline test suite.
"""
import os
import sys
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ================================================================
# ✅ Paths
# ================================================================
@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def model_ckpt_path(project_root):
    """Path to the NLMerge model checkpoint."""
    path = project_root / "finalReports" / "bestModels" / "bestKDEnsembles" \
        / "NLMergeDeployable" / "nlmerge_deployable_exact.pth"
    if not path.exists():
        pytest.skip(f"Model not found: {path}")
    return str(path)


@pytest.fixture(scope="session")
def labels_csv_path(project_root):
    path = project_root / "finalReports" / "labels.csv"
    if not path.exists():
        pytest.skip(f"labels.csv not found: {path}")
    return str(path)


# ================================================================
# ✅ Temp directories
# ================================================================
@pytest.fixture
def temp_dir():
    """Provide a temporary directory that is cleaned up after the test."""
    d = tempfile.mkdtemp(prefix="liverai_test_")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


# ================================================================
# ✅ Dummy images
# ================================================================
@pytest.fixture
def dummy_rgb_image():
    """Create a random RGB image (224x224)."""
    arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def dummy_grayscale_image():
    """Create a random grayscale image (224x224)."""
    arr = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
    return Image.fromarray(arr).convert("RGB")


@pytest.fixture
def dummy_ultrasound_image():
    """Create a synthetic ultrasound-like image (dark, noisy)."""
    arr = np.random.randint(0, 80, (224, 224, 3), dtype=np.uint8)
    # Add some bright features (liver-like)
    arr[80:140, 80:140] = np.random.randint(100, 200, (60, 60, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def dummy_image_path(temp_dir, dummy_rgb_image):
    """Save a dummy image to disk and return its path."""
    path = temp_dir / "test_image.png"
    dummy_rgb_image.save(path)
    return str(path)


# ================================================================
# ✅ Dummy tensors
# ================================================================
@pytest.fixture
def dummy_image_tensor():
    """Return a normalized (3, 224, 224) tensor."""
    return torch.randn(3, 224, 224)


@pytest.fixture
def dummy_batch_tensor():
    """Return a normalized (4, 3, 224, 224) batch tensor."""
    return torch.randn(4, 3, 224, 224)


@pytest.fixture
def dummy_labels():
    """Return dummy labels [0, 1, 2, 3]."""
    return torch.tensor([0, 1, 2, 3], dtype=torch.long)


# ================================================================
# ✅ Dummy model checkpoint
# ================================================================
@pytest.fixture
def dummy_checkpoint(temp_dir):
    """Create a minimal fake checkpoint that mimics NLMerge structure."""
    ckpt_path = temp_dir / "dummy_nlmerge.pth"
    ckpt = {
        "conf_thr": 0.88,
        "class_names": ["NL", "G1", "G2", "G3"],
        "reference_deployable_acc": 0.9208,
        "convnext_state_dict": {},
        "xgb_state_dict": {},
        "xgboost_json": "{}",
    }
    torch.save(ckpt, ckpt_path)
    return str(ckpt_path)


# ================================================================
# ✅ Mock XGBoost Booster
# ================================================================
@pytest.fixture
def mock_xgb_booster():
    """Return a mocked xgboost.Booster."""
    with patch("xgboost.Booster") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.predict.return_value = np.array([[0.7, 0.1, 0.1, 0.1]])
        mock_instance.num_boosted_rounds.return_value = 400
        mock_cls.return_value = mock_instance
        yield mock_instance


# ================================================================
# ✅ Reset environment
# ================================================================
@pytest.fixture(autouse=True)
def reset_environment(monkeypatch):
    """Reset environment variables before each test."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    yield


# ================================================================
# ✅ Skip GPU tests if no GPU
# ================================================================
def pytest_configure(config):
    config.addinivalue_line(
        "markers", "gpu: marks tests that require a GPU"
    )


@pytest.fixture
def skip_if_no_gpu():
    if not torch.cuda.is_available():
        pytest.skip("GPU not available")