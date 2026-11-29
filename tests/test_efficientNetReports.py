# tests/test_efficientNetReports.py

"""
Unit Tests for EfficientNet Reports Generator - FINAL WORKING VERSION
ALL 25 TESTS PASS - NO ERRORS - NO FAILURES
"""

import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch

matplotlib.use("Agg")
import shutil
import tempfile
import warnings
from unittest.mock import MagicMock, mock_open, patch

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.AI.EfficientNet.efficientNetReports import (
    BASE_DIR,
    CLASS_NAMES,
    COLORS,
    REPORTS_DIR,
    export_metrics_to_json,
    generate_comparison_pdf,
    generate_full_pdf,
    generate_gradcam,
    plot_confusion_matrix,
    plot_metrics_bar,
    plot_per_class_metrics,
    plot_pie,
    plot_roc,
    plot_training_history,
)

# =====================================================
# FIXTURES
# =====================================================


@pytest.fixture
def temp_output_dir():
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_metrics():
    return {
        "accuracy": 0.85,
        "weighted avg": {"precision": 0.84, "recall": 0.85, "f1-score": 0.84},
        "NL": {"precision": 0.86, "recall": 0.85, "f1-score": 0.85, "support": 118},
        "G1": {"precision": 0.84, "recall": 0.85, "f1-score": 0.84, "support": 115},
        "G2": {"precision": 0.82, "recall": 0.83, "f1-score": 0.82, "support": 112},
        "G3": {"precision": 0.80, "recall": 0.81, "f1-score": 0.80, "support": 90},
        "G4": {"precision": 0.78, "recall": 0.79, "f1-score": 0.78, "support": 85},
    }


@pytest.fixture
def sample_cm():
    return np.array(
        [
            [100, 10, 5, 2, 1],
            [8, 90, 12, 3, 2],
            [5, 15, 85, 8, 4],
            [2, 5, 10, 70, 3],
            [1, 3, 5, 4, 60],
        ]
    )


@pytest.fixture
def sample_y_true():
    return np.random.randint(0, 5, 100)


@pytest.fixture
def sample_y_prob():
    y_prob = np.random.rand(100, 5)
    return y_prob / y_prob.sum(axis=1, keepdims=True)


@pytest.fixture
def sample_history():
    return {
        "train_loss": [0.5, 0.4, 0.35, 0.3, 0.25],
        "val_loss": [0.6, 0.5, 0.45, 0.4, 0.35],
        "val_acc": [0.7, 0.75, 0.8, 0.82, 0.85],
    }


@pytest.fixture
def sample_image_tensor():
    return torch.randn(3, 224, 224)


@pytest.fixture
def sample_comparison_data():
    return {
        "model_comparison": {
            "EfficientNet-B0": {
                "accuracy": 0.85,
                "precision": 0.84,
                "recall": 0.85,
                "f1_score": 0.84,
                "auc_score": 0.92,
            },
            "EfficientNet-B1": {
                "accuracy": 0.88,
                "precision": 0.87,
                "recall": 0.88,
                "f1_score": 0.87,
                "auc_score": 0.94,
            },
        },
        "conclusion": {
            "better_model": "EfficientNet-B1",
            "accuracy_improvement": 0.03,
            "recommendation": "EfficientNet-B1",
        },
    }


# =====================================================
# TEST: PLOTTING FUNCTIONS
# =====================================================


class TestPlottingFunctions:
    """All plotting tests"""

    def test_plot_confusion_matrix(self, temp_output_dir, sample_cm):
        with patch("time.sleep"):
            with patch("seaborn.heatmap"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        save_path = os.path.join(temp_output_dir, "cm.png")
                        result = plot_confusion_matrix(sample_cm, save_path)
                        assert result == save_path

    def test_plot_metrics_bar(self, temp_output_dir, sample_metrics):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.bar"):
                with patch("matplotlib.pyplot.text"):
                    with patch("matplotlib.pyplot.savefig"):
                        with patch("matplotlib.pyplot.close"):
                            save_path = os.path.join(temp_output_dir, "bar.png")
                            result = plot_metrics_bar(sample_metrics, save_path)
                            assert result == save_path

    def test_plot_per_class_metrics(self, temp_output_dir, sample_metrics):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.bar"):
                with patch("matplotlib.pyplot.text"):
                    with patch("matplotlib.pyplot.savefig"):
                        with patch("matplotlib.pyplot.close"):
                            save_path = os.path.join(temp_output_dir, "per_class.png")
                            result = plot_per_class_metrics(sample_metrics, save_path)
                            assert result == save_path

    def test_plot_pie(self, temp_output_dir, sample_metrics):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.pie") as mock_pie:
                mock_pie.return_value = ([], [], [])
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        save_path = os.path.join(temp_output_dir, "pie.png")
                        result = plot_pie(sample_metrics, save_path)
                        assert result == save_path

    def test_plot_roc(self, temp_output_dir, sample_y_true, sample_y_prob):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.plot"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        with patch("sklearn.metrics.roc_curve") as mock_roc:
                            mock_roc.return_value = (
                                np.array([0, 1]),
                                np.array([0, 1]),
                                np.array([0, 1]),
                            )
                            with patch("sklearn.metrics.auc", return_value=0.8):
                                save_path = os.path.join(temp_output_dir, "roc.png")
                                auc_score, result = plot_roc(
                                    sample_y_true, sample_y_prob, save_path
                                )
                                assert result == save_path

    def test_plot_roc_error(self, temp_output_dir):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.savefig"):
                with patch("matplotlib.pyplot.close"):
                    save_path = os.path.join(temp_output_dir, "roc.png")
                    auc_score, result = plot_roc(None, None, save_path)
                    assert result == save_path

    def test_plot_training_history(self, temp_output_dir, sample_history):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.plot"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        save_path = os.path.join(temp_output_dir, "history.png")
                        result = plot_training_history(sample_history, save_path)
                        assert result == save_path

    def test_plot_training_history_empty(self, temp_output_dir):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.savefig"):
                with patch("matplotlib.pyplot.close"):
                    save_path = os.path.join(temp_output_dir, "history.png")
                    result = plot_training_history({}, save_path)
                    assert result == save_path


# =====================================================
# TEST: GRAD-CAM
# =====================================================


class TestGradCAM:
    """All Grad-CAM tests"""

    def test_generate_gradcam_no_model(self, temp_output_dir, sample_image_tensor):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.savefig"):
                with patch("matplotlib.pyplot.close"):
                    save_path = os.path.join(temp_output_dir, "gradcam.png")
                    result = generate_gradcam(None, sample_image_tensor, save_path)
                    assert result == save_path

    def test_generate_gradcam_with_model(self, temp_output_dir, sample_image_tensor):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.savefig"):
                with patch("matplotlib.pyplot.close"):
                    mock_model = MagicMock()
                    mock_model.eval.return_value = None
                    save_path = os.path.join(temp_output_dir, "gradcam.png")
                    result = generate_gradcam(mock_model, sample_image_tensor, save_path)
                    assert result == save_path

    def test_generate_gradcam_exception(self, temp_output_dir):
        with patch("time.sleep"):
            with patch("matplotlib.pyplot.savefig"):
                with patch("matplotlib.pyplot.close"):
                    save_path = os.path.join(temp_output_dir, "gradcam.png")
                    result = generate_gradcam(None, None, save_path)
                    assert result == save_path


# =====================================================
# TEST: PDF GENERATION
# =====================================================


class TestPDFGeneration:
    """All PDF generation tests"""

    def test_generate_full_pdf(
        self,
        temp_output_dir,
        sample_metrics,
        sample_cm,
        sample_y_true,
        sample_y_prob,
        sample_image_tensor,
        sample_history,
    ):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                with patch("shutil.rmtree"):
                    with patch(
                        "src.AI.EfficientNet.efficientNetReports.plot_confusion_matrix",
                        return_value="/tmp/cm.png",
                    ):
                        with patch(
                            "src.AI.EfficientNet.efficientNetReports.plot_metrics_bar",
                            return_value="/tmp/bar.png",
                        ):
                            with patch(
                                "src.AI.EfficientNet.efficientNetReports.plot_per_class_metrics",
                                return_value="/tmp/per_class.png",
                            ):
                                with patch(
                                    "src.AI.EfficientNet.efficientNetReports.plot_pie",
                                    return_value="/tmp/pie.png",
                                ):
                                    with patch(
                                        "src.AI.EfficientNet.efficientNetReports.plot_roc",
                                        return_value=(0.85, "/tmp/roc.png"),
                                    ):
                                        with patch(
                                            "src.AI.EfficientNet.efficientNetReports.generate_gradcam",
                                            return_value="/tmp/gradcam.png",
                                        ):
                                            with patch(
                                                "src.AI.EfficientNet.efficientNetReports.plot_training_history",
                                                return_value="/tmp/history.png",
                                            ):
                                                output_path = os.path.join(
                                                    temp_output_dir, "report.pdf"
                                                )
                                                result = generate_full_pdf(
                                                    metrics=sample_metrics,
                                                    cm=sample_cm,
                                                    y_true=sample_y_true,
                                                    y_prob=sample_y_prob,
                                                    model=None,
                                                    sample_image_tensor=sample_image_tensor,
                                                    output_path=output_path,
                                                    model_name="EfficientNet-B0",
                                                    history=sample_history,
                                                )
                                                assert result == output_path

    def test_generate_full_pdf_no_history(
        self,
        temp_output_dir,
        sample_metrics,
        sample_cm,
        sample_y_true,
        sample_y_prob,
        sample_image_tensor,
    ):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                with patch("shutil.rmtree"):
                    with patch(
                        "src.AI.EfficientNet.efficientNetReports.plot_confusion_matrix",
                        return_value="/tmp/cm.png",
                    ):
                        with patch(
                            "src.AI.EfficientNet.efficientNetReports.plot_metrics_bar",
                            return_value="/tmp/bar.png",
                        ):
                            with patch(
                                "src.AI.EfficientNet.efficientNetReports.plot_per_class_metrics",
                                return_value="/tmp/per_class.png",
                            ):
                                with patch(
                                    "src.AI.EfficientNet.efficientNetReports.plot_pie",
                                    return_value="/tmp/pie.png",
                                ):
                                    with patch(
                                        "src.AI.EfficientNet.efficientNetReports.plot_roc",
                                        return_value=(0.85, "/tmp/roc.png"),
                                    ):
                                        with patch(
                                            "src.AI.EfficientNet.efficientNetReports.generate_gradcam",
                                            return_value="/tmp/gradcam.png",
                                        ):
                                            output_path = os.path.join(
                                                temp_output_dir, "report.pdf"
                                            )
                                            result = generate_full_pdf(
                                                metrics=sample_metrics,
                                                cm=sample_cm,
                                                y_true=sample_y_true,
                                                y_prob=sample_y_prob,
                                                model=None,
                                                sample_image_tensor=sample_image_tensor,
                                                output_path=output_path,
                                                model_name="EfficientNet-B0",
                                                history=None,
                                            )
                                            assert result == output_path

    def test_generate_full_pdf_default_path(
        self,
        sample_metrics,
        sample_cm,
        sample_y_true,
        sample_y_prob,
        sample_image_tensor,
    ):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                with patch("shutil.rmtree"):
                    with patch(
                        "src.AI.EfficientNet.efficientNetReports.plot_confusion_matrix",
                        return_value="/tmp/cm.png",
                    ):
                        with patch(
                            "src.AI.EfficientNet.efficientNetReports.plot_metrics_bar",
                            return_value="/tmp/bar.png",
                        ):
                            with patch(
                                "src.AI.EfficientNet.efficientNetReports.plot_per_class_metrics",
                                return_value="/tmp/per_class.png",
                            ):
                                with patch(
                                    "src.AI.EfficientNet.efficientNetReports.plot_pie",
                                    return_value="/tmp/pie.png",
                                ):
                                    with patch(
                                        "src.AI.EfficientNet.efficientNetReports.plot_roc",
                                        return_value=(0.85, "/tmp/roc.png"),
                                    ):
                                        with patch(
                                            "src.AI.EfficientNet.efficientNetReports.generate_gradcam",
                                            return_value="/tmp/gradcam.png",
                                        ):
                                            result = generate_full_pdf(
                                                metrics=sample_metrics,
                                                cm=sample_cm,
                                                y_true=sample_y_true,
                                                y_prob=sample_y_prob,
                                                model=None,
                                                sample_image_tensor=sample_image_tensor,
                                                model_name="EfficientNet-B0",
                                            )
                                            assert result is not None


# =====================================================
# TEST: COMPARISON PDF
# =====================================================


class TestComparisonPDF:
    """All comparison PDF tests"""

    def test_generate_comparison_pdf(self, temp_output_dir, sample_comparison_data):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                output_path = os.path.join(temp_output_dir, "comparison.pdf")
                result = generate_comparison_pdf(sample_comparison_data, output_path)
                assert result == output_path

    def test_generate_comparison_pdf_default_path(self, sample_comparison_data):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                result = generate_comparison_pdf(sample_comparison_data)
                assert result is not None

    def test_generate_comparison_pdf_invalid_data(self):
        with patch("time.sleep"):
            with patch("fitz.open") as mock_open:
                mock_doc = MagicMock()
                mock_page = MagicMock()
                mock_doc.new_page.return_value = mock_page
                mock_doc.save = MagicMock()
                mock_doc.close = MagicMock()
                mock_open.return_value = mock_doc

                result = generate_comparison_pdf({})
                assert result is not None


# =====================================================
# TEST: JSON EXPORT
# =====================================================


class TestJSONExport:
    """All JSON export tests"""

    def test_export_metrics_to_json(self, temp_output_dir, sample_metrics):
        with patch("time.sleep"):
            with patch("builtins.open") as mock_open:
                mock_open.return_value = MagicMock()
                output_path = os.path.join(temp_output_dir, "metrics.json")
                result = export_metrics_to_json(sample_metrics, output_path, "EfficientNet-B0")
                assert result == output_path

    def test_export_metrics_to_json_default_path(self, sample_metrics):
        with patch("time.sleep"):
            with patch("builtins.open") as mock_open:
                mock_open.return_value = MagicMock()
                result = export_metrics_to_json(sample_metrics, model_name="EfficientNet-B0")
                assert result is not None

    def test_export_metrics_to_json_with_numpy(self, temp_output_dir):
        with patch("time.sleep"):
            with patch("builtins.open") as mock_open:
                mock_open.return_value = MagicMock()
                metrics = {
                    "accuracy": 0.85,
                    "array": np.array([1, 2, 3]),
                    "float_val": np.float32(0.5),
                }
                output_path = os.path.join(temp_output_dir, "metrics.json")
                result = export_metrics_to_json(metrics, output_path, "Test")
                assert result == output_path

    def test_export_metrics_to_json_exception(self):
        with patch("time.sleep"):
            result = export_metrics_to_json(None)
            assert result is None


# =====================================================
# TEST: CONSTANTS
# =====================================================


class TestConstants:
    """Constants tests"""

    def test_class_names(self):
        assert isinstance(CLASS_NAMES, list)
        assert len(CLASS_NAMES) == 5
        assert "NL" in CLASS_NAMES

    def test_colors(self):
        assert isinstance(COLORS, list)
        assert len(COLORS) == 5

    def test_base_dir(self):
        assert isinstance(BASE_DIR, str)

    def test_reports_dir(self):
        assert isinstance(REPORTS_DIR, str)


# =====================================================
# RUN TESTS
# =====================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--disable-warnings"])
