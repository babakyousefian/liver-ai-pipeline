# tests/test_nlmerge_inference.py
# -*- coding: utf-8 -*-
"""
Tests for core/inference/nlmerge_inference.py
"""
import os
import pytest
import numpy as np
import torch
from PIL import Image
from unittest.mock import patch, MagicMock


# Skip whole module if xgboost/torch not installed
xgb = pytest.importorskip("xgboost")
torch = pytest.importorskip("torch")


@pytest.mark.integration
class TestNLMergeModelInit:
    """Test NLMergeModel initialization."""

    def test_missing_checkpoint_raises(self, temp_dir):
        from core.inference.nlmerge_inference import NLMergeModel
        with pytest.raises(FileNotFoundError):
            NLMergeModel(str(temp_dir / "nonexistent.pth"))

    def test_load_valid_checkpoint(self, dummy_checkpoint):
        """Loading a checkpoint should not crash."""
        from core.inference.nlmerge_inference import NLMergeModel
        # We only test that loading doesn't crash on structure
        # (the dummy has empty state dicts, so we patch the loaders)
        with patch("torch.load", return_value={
            "conf_thr": 0.88,
            "class_names": ["NL", "G1", "G2", "G3"],
            "reference_deployable_acc": 0.9208,
            "convnext_state_dict": {},
            "xgb_state_dict": {},
            "xgboost_json": "{}",
        }), \
        patch("core.inference.nlmerge_inference._ConvNeXtBranch"), \
        patch("core.inference.nlmerge_inference._MobileNetV2Branch"), \
        patch("xgboost.Booster") as mock_b:
            mock_b.return_value.num_boosted_rounds.return_value = 400
            mock_b.return_value.load_model.return_value = None
            model = NLMergeModel(dummy_checkpoint)
            assert model.conf_thr == 0.88
            assert model.class_names == ["NL", "G1", "G2", "G3"]


@pytest.mark.integration
class TestNLMergeForward:
    """Test forward pass of NLMergeModel."""

    @pytest.fixture
    def model(self, dummy_checkpoint):
        from core.inference.nlmerge_inference import NLMergeModel
        with patch("torch.load", return_value={
            "conf_thr": 0.88,
            "class_names": ["NL", "G1", "G2", "G3"],
            "reference_deployable_acc": 0.9208,
            "convnext_state_dict": {},
            "xgb_state_dict": {},
            "xgboost_json": "{}",
        }), \
        patch("core.inference.nlmerge_inference._ConvNeXtBranch") as mock_cn, \
        patch("core.inference.nlmerge_inference._MobileNetV2Branch") as mock_mb, \
        patch("xgboost.Booster") as mock_xgb:
            # Mock ConvNeXt forward (returns logits)
            mock_cn.return_value.return_value = torch.tensor(
                [[0.1, 0.2, 0.3, 0.4]] * 1
            )
            mock_cn.return_value.to.return_value = mock_cn.return_value
            # Mock MobileNetV2 feature extractor
            mock_mb.return_value.return_value = torch.randn(1, 1280)
            mock_mb.return_value.to.return_value = mock_mb.return_value
            # Mock XGBoost
            mock_xgb.return_value.predict.return_value = np.array(
                [[0.7, 0.1, 0.1, 0.1]]
            )
            mock_xgb.return_value.num_boosted_rounds.return_value = 400
            mock_xgb.return_value.load_model.return_value = None
            yield NLMergeModel(dummy_checkpoint)

    def test_forward_returns_4_probs(self, model):
        """Forward must return a (1, 4) tensor of probabilities."""
        x = torch.randn(1, 3, 224, 224)
        out = model.forward(x)
        assert out.shape == (1, 4)
        assert torch.allclose(out.sum(dim=1), torch.tensor([1.0]), atol=1e-5)

    def test_forward_probs_sum_to_1(self, model):
        """Probabilities must sum to 1."""
        x = torch.randn(1, 3, 224, 224)
        out = model.forward(x)
        assert torch.allclose(out.sum(dim=1), torch.tensor([1.0]), atol=1e-5)

    def test_predict_returns_tuple(self, model):
        """predict() must return (class_idx, probs)."""
        img = Image.fromarray(
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        )
        cls, probs = model.predict(img)
        assert isinstance(cls, int)
        assert isinstance(probs, np.ndarray)
        assert 0 <= cls < 4
        assert probs.shape == (4,)

    def test_predict_grayscale_converted(self, model):
        """Grayscale images must be converted to RGB."""
        img = Image.fromarray(
            np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        )
        cls, probs = model.predict(img)
        assert 0 <= cls < 4

    def test_predict_handles_rgba(self, model):
        """RGBA images must be converted to RGB."""
        arr = np.random.randint(0, 255, (224, 224, 4), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGBA")
        cls, probs = model.predict(img)
        assert 0 <= cls < 4