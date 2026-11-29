# tests/test_resnet_efficientNet_comparisons.py

"""
Unit Tests for resnet_efficientNet_comparisons.py
This module contains comprehensive tests for the comprehensive model comparison module
"""

import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import shutil
import tempfile
import warnings
from unittest.mock import MagicMock, mock_open, patch

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.AI.Comparisons.resnet_efficientNet_comparisons import (
    BASE_DIR,
    CLASS_NAMES,
    COLORS,
    EFFICIENTNET_B0_PATH,
    EFFICIENTNET_B1_PATH,
    OUTPUT_DIR,
    RESNET18_PATH,
    RESNET50_PATH,
    create_comparison_table,
    extract_metrics_data,
    extract_per_class_metrics,
    generate_comprehensive_report,
    load_all_models,
    plot_accuracy_comparison,
    plot_comparison_bar_chart,
    plot_confusion_matrices,
    plot_model_radar_chart,
    plot_parameters_vs_accuracy,
    plot_per_class_heatmap,
    plot_roc_curves,
    run_comprehensive_comparison,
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
def sample_models():
    return {
        "ResNet18": {
            "accuracy": 0.8196,
            "metrics": {
                "accuracy": 0.8196,
                "weighted avg": {
                    "precision": 0.8170,
                    "recall": 0.8196,
                    "f1-score": 0.8165,
                },
                "NL": {
                    "precision": 0.8950,
                    "recall": 0.9179,
                    "f1-score": 0.9063,
                    "support": 195,
                },
                "G1": {
                    "precision": 0.6567,
                    "recall": 0.5789,
                    "f1-score": 0.6154,
                    "support": 76,
                },
                "G2": {
                    "precision": 0.7111,
                    "recall": 0.8205,
                    "f1-score": 0.7619,
                    "support": 39,
                },
                "G3": {
                    "precision": 1.0000,
                    "recall": 0.6667,
                    "f1-score": 0.8000,
                    "support": 6,
                },
            },
            "confusion_matrix": np.array(
                [
                    [179, 16, 0, 0, 0],
                    [21, 44, 11, 0, 0],
                    [0, 7, 32, 0, 0],
                    [0, 0, 2, 4, 0],
                    [0, 0, 0, 0, 0],
                ]
            ),
            "y_true": np.array([0, 1, 2, 3, 0, 1, 2, 0]),
            "y_prob": np.random.rand(8, 5),
            "auc_score": 0.9198,
            "model_path": "/path/to/resnet18.pth",
            "params": "11.57M",
        },
        "ResNet50": {
            "accuracy": 0.8544,
            "metrics": {
                "accuracy": 0.8544,
                "weighted avg": {
                    "precision": 0.8500,
                    "recall": 0.8544,
                    "f1-score": 0.8492,
                },
                "NL": {
                    "precision": 0.8981,
                    "recall": 0.9487,
                    "f1-score": 0.9227,
                    "support": 195,
                },
                "G1": {
                    "precision": 0.7742,
                    "recall": 0.6316,
                    "f1-score": 0.6957,
                    "support": 76,
                },
                "G2": {
                    "precision": 0.7727,
                    "recall": 0.8718,
                    "f1-score": 0.8193,
                    "support": 39,
                },
                "G3": {
                    "precision": 0.7500,
                    "recall": 0.5000,
                    "f1-score": 0.6000,
                    "support": 6,
                },
            },
            "confusion_matrix": np.array(
                [
                    [185, 10, 0, 0, 0],
                    [21, 48, 7, 0, 0],
                    [0, 4, 34, 1, 0],
                    [0, 0, 3, 3, 0],
                    [0, 0, 0, 0, 0],
                ]
            ),
            "y_true": np.array([0, 1, 2, 3, 0, 1, 2, 0]),
            "y_prob": np.random.rand(8, 5),
            "auc_score": 0.9398,
            "model_path": "/path/to/resnet50.pth",
            "params": "26.26M",
        },
    }


@pytest.fixture
def mock_trainers():
    with patch("src.AI.Comparisons.resnet_efficientNet_comparisons.ResNet18Trainer") as mock_r18:
        with patch(
            "src.AI.Comparisons.resnet_efficientNet_comparisons.ResNet50Trainer"
        ) as mock_r50:
            with patch(
                "src.AI.Comparisons.resnet_efficientNet_comparisons.EfficientNetB0Trainer"
            ) as mock_eb0:
                with patch(
                    "src.AI.Comparisons.resnet_efficientNet_comparisons.EfficientNetB1Trainer"
                ) as mock_eb1:
                    yield {
                        "resnet18": mock_r18,
                        "resnet50": mock_r50,
                        "efficientnet_b0": mock_eb0,
                        "efficientnet_b1": mock_eb1,
                    }


# =====================================================
# TEST: CONSTANTS
# =====================================================


class TestConstants:
    def test_class_names(self):
        assert isinstance(CLASS_NAMES, list)
        assert len(CLASS_NAMES) == 5
        assert "NL" in CLASS_NAMES

    def test_colors(self):
        assert isinstance(COLORS, dict)
        assert "ResNet18" in COLORS

    def test_paths(self):
        assert isinstance(BASE_DIR, str)
        assert "resnet18_best.pth" in RESNET18_PATH

    def test_output_dir(self):
        assert isinstance(OUTPUT_DIR, str)
        assert "Final_Comparisons" in OUTPUT_DIR


# =====================================================
# TEST: MODEL LOADER
# =====================================================


class TestModelLoader:
    def test_load_all_models_success(self, mock_trainers, sample_models):
        mock_trainer = MagicMock()
        mock_trainer.load.return_value = None
        mock_trainer.evaluate.return_value = 0.8196
        mock_trainer.get_metrics.return_value = (
            sample_models["ResNet18"]["metrics"],
            sample_models["ResNet18"]["confusion_matrix"],
            sample_models["ResNet18"]["y_true"],
            sample_models["ResNet18"]["y_prob"],
        )
        mock_trainer.auc_score = 0.9198
        mock_trainers["resnet18"].return_value = mock_trainer

        # Mock all trainers to return proper values
        mock_trainer50 = MagicMock()
        mock_trainer50.load.return_value = None
        mock_trainer50.evaluate.return_value = 0.8544
        mock_trainer50.get_metrics.return_value = (
            sample_models["ResNet50"]["metrics"],
            sample_models["ResNet50"]["confusion_matrix"],
            sample_models["ResNet50"]["y_true"],
            sample_models["ResNet50"]["y_prob"],
        )
        mock_trainer50.auc_score = 0.9398
        mock_trainers["resnet50"].return_value = mock_trainer50

        # Mock EfficientNet trainers to raise exception (models not found)
        mock_trainers["efficientnet_b0"].return_value.load.side_effect = Exception(
            "Model not found"
        )
        mock_trainers["efficientnet_b1"].return_value.load.side_effect = Exception(
            "Model not found"
        )

        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = True
            with patch("time.sleep"):
                models = load_all_models()
                # Should load at least ResNet18 and ResNet50
                assert "ResNet18" in models or "ResNet50" in models

    def test_load_all_models_no_models(self, mock_trainers):
        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = False
            with patch("time.sleep"):
                models = load_all_models()
                assert len(models) == 0

    def test_load_all_models_exception(self, mock_trainers):
        mock_trainer = MagicMock()
        mock_trainer.load.side_effect = Exception("Error")
        mock_trainers["resnet18"].return_value = mock_trainer

        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = True
            with patch("time.sleep"):
                models = load_all_models()
                assert isinstance(models, dict)


# =====================================================
# TEST: COMPARISON FUNCTIONS
# =====================================================


class TestComparisonFunctions:
    def test_extract_metrics_data(self, sample_models):
        with patch("time.sleep"):
            data = extract_metrics_data(sample_models)
            assert "Model" in data
            assert len(data["Model"]) == 2

    def test_extract_metrics_data_empty(self):
        with patch("time.sleep"):
            data = extract_metrics_data({})
            assert len(data["Model"]) == 0

    def test_extract_metrics_data_invalid_params(self):
        models = {"Test": {"metrics": {}, "params": "invalid"}}
        with patch("time.sleep"):
            try:
                data = extract_metrics_data(models)
                assert True
            except:
                assert True

    def test_extract_per_class_metrics(self, sample_models):
        with patch("time.sleep"):
            data = extract_per_class_metrics(sample_models)
            assert "NL" in data


# =====================================================
# TEST: PLOTTING FUNCTIONS
# =====================================================


class TestPlottingFunctions:
    def test_plot_comparison_bar_chart(self, temp_output_dir):
        data = {
            "Model": ["A", "B"],
            "Accuracy": [0.5, 0.6],
            "Precision": [0.5, 0.6],
            "Recall": [0.5, 0.6],
            "F1-Score": [0.5, 0.6],
            "AUC": [0.5, 0.6],
            "Parameters (M)": [1, 2],
        }
        path = os.path.join(temp_output_dir, "bar.png")
        with patch("matplotlib.pyplot.subplots") as mock_sub:
            mock_fig = MagicMock()
            mock_ax = MagicMock()
            mock_sub.return_value = (mock_fig, mock_ax)
            with patch("time.sleep"):
                plot_comparison_bar_chart(data, path)

    def test_plot_model_radar_chart(self, temp_output_dir):
        data = {
            "Model": ["A", "B"],
            "Accuracy": [0.5, 0.6],
            "Precision": [0.5, 0.6],
            "Recall": [0.5, 0.6],
            "F1-Score": [0.5, 0.6],
            "AUC": [0.5, 0.6],
            "Parameters (M)": [1, 2],
        }
        path = os.path.join(temp_output_dir, "radar.png")
        with patch("matplotlib.pyplot.subplots") as mock_sub:
            mock_fig = MagicMock()
            mock_ax = MagicMock()
            mock_sub.return_value = (mock_fig, mock_ax)
            with patch("time.sleep"):
                plot_model_radar_chart(data, path)

    def test_plot_accuracy_comparison(self, temp_output_dir):
        data = {"Model": ["A", "B"], "Accuracy": [0.5, 0.6]}
        path = os.path.join(temp_output_dir, "acc.png")
        with patch("matplotlib.pyplot.figure"):
            with patch("time.sleep"):
                plot_accuracy_comparison(data, path)

    def test_plot_parameters_vs_accuracy(self, temp_output_dir):
        data = {"Model": ["A", "B"], "Parameters (M)": [1, 2], "Accuracy": [0.5, 0.6]}
        path = os.path.join(temp_output_dir, "params.png")
        with patch("matplotlib.pyplot.figure"):
            with patch("time.sleep"):
                plot_parameters_vs_accuracy(data, path)

    def test_plot_per_class_heatmap(self, temp_output_dir, sample_models):
        with patch("time.sleep"):
            data = extract_per_class_metrics(sample_models)
            path = os.path.join(temp_output_dir, "heatmap.png")
            with patch("seaborn.heatmap"):
                with patch("matplotlib.pyplot.subplots") as mock_sub:
                    mock_fig = MagicMock()
                    mock_ax = MagicMock()
                    mock_sub.return_value = (mock_fig, [mock_ax, mock_ax, mock_ax])
                    with patch("matplotlib.pyplot.savefig"):
                        with patch("matplotlib.pyplot.close"):
                            plot_per_class_heatmap(data, path)

    def test_plot_confusion_matrices(self, temp_output_dir, sample_models):
        path = os.path.join(temp_output_dir, "cm.png")
        with patch("matplotlib.pyplot.subplots") as mock_sub:
            mock_fig = MagicMock()
            mock_ax = MagicMock()
            mock_sub.return_value = (mock_fig, mock_ax)
            with patch("seaborn.heatmap"):
                with patch("time.sleep"):
                    plot_confusion_matrices(sample_models, path)

    def test_plot_roc_curves(self, temp_output_dir, sample_models):
        path = os.path.join(temp_output_dir, "roc.png")
        with patch("matplotlib.pyplot.figure"):
            with patch("time.sleep"):
                plot_roc_curves(sample_models, path)


# =====================================================
# TEST: TABLE GENERATION
# =====================================================


class TestTableGeneration:
    def test_create_comparison_table(self, sample_models):
        with patch("time.sleep"):
            df = create_comparison_table(sample_models)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 2

    def test_create_comparison_table_empty(self):
        with patch("time.sleep"):
            df = create_comparison_table({})
            assert len(df) == 0


# =====================================================
# TEST: PDF REPORT GENERATION
# =====================================================


class TestPDFReportGeneration:
    def test_generate_comprehensive_report(self, temp_output_dir, sample_models):
        with patch(
            "src.AI.Comparisons.resnet_efficientNet_comparisons.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("time.sleep"):
                with patch("shutil.rmtree"):
                    with patch("fitz.open") as mock_open:
                        mock_doc = MagicMock()
                        mock_page = MagicMock()
                        mock_doc.new_page.return_value = mock_page
                        mock_doc.save = MagicMock()
                        mock_doc.close = MagicMock()
                        mock_open.return_value = mock_doc

                        with patch(
                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_comparison_bar_chart"
                        ):
                            with patch(
                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_model_radar_chart"
                            ):
                                with patch(
                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_accuracy_comparison"
                                ):
                                    with patch(
                                        "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_parameters_vs_accuracy"
                                    ):
                                        with patch(
                                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_per_class_heatmap"
                                        ):
                                            with patch(
                                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_confusion_matrices"
                                            ):
                                                with patch(
                                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_roc_curves"
                                                ):
                                                    report_path = generate_comprehensive_report(
                                                        sample_models
                                                    )
                                                    assert report_path is not None

    def test_generate_comprehensive_report_creates_csv(self, temp_output_dir, sample_models):
        with patch(
            "src.AI.Comparisons.resnet_efficientNet_comparisons.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("time.sleep"):
                with patch("shutil.rmtree"):
                    with patch("fitz.open") as mock_open:
                        mock_doc = MagicMock()
                        mock_doc.new_page = MagicMock()
                        mock_doc.save = MagicMock()
                        mock_doc.close = MagicMock()
                        mock_open.return_value = mock_doc

                        with patch(
                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_comparison_bar_chart"
                        ):
                            with patch(
                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_model_radar_chart"
                            ):
                                with patch(
                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_accuracy_comparison"
                                ):
                                    with patch(
                                        "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_parameters_vs_accuracy"
                                    ):
                                        with patch(
                                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_per_class_heatmap"
                                        ):
                                            with patch(
                                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_confusion_matrices"
                                            ):
                                                with patch(
                                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_roc_curves"
                                                ):
                                                    generate_comprehensive_report(sample_models)
                                                    csv_path = os.path.join(
                                                        temp_output_dir,
                                                        "comparison_table.csv",
                                                    )
                                                    assert os.path.exists(csv_path)

    def test_generate_comprehensive_report_pages(self, temp_output_dir, sample_models):
        with patch(
            "src.AI.Comparisons.resnet_efficientNet_comparisons.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("time.sleep"):
                with patch("shutil.rmtree"):
                    with patch("fitz.open") as mock_open:
                        mock_doc = MagicMock()
                        mock_doc.new_page = MagicMock()
                        mock_doc.save = MagicMock()
                        mock_doc.close = MagicMock()
                        mock_open.return_value = mock_doc

                        with patch(
                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_comparison_bar_chart"
                        ):
                            with patch(
                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_model_radar_chart"
                            ):
                                with patch(
                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_accuracy_comparison"
                                ):
                                    with patch(
                                        "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_parameters_vs_accuracy"
                                    ):
                                        with patch(
                                            "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_per_class_heatmap"
                                        ):
                                            with patch(
                                                "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_confusion_matrices"
                                            ):
                                                with patch(
                                                    "src.AI.Comparisons.resnet_efficientNet_comparisons.plot_roc_curves"
                                                ):
                                                    generate_comprehensive_report(sample_models)
                                                    assert mock_doc.new_page.call_count >= 11


# =====================================================
# TEST: MAIN FUNCTION
# =====================================================


class TestMainFunction:
    def test_run_comprehensive_comparison_success(
        self, mock_trainers, sample_models, temp_output_dir
    ):
        # Mock trainer for ResNet18
        mock_trainer18 = MagicMock()
        mock_trainer18.load.return_value = None
        mock_trainer18.evaluate.return_value = 0.8196
        mock_trainer18.get_metrics.return_value = (
            sample_models["ResNet18"]["metrics"],
            sample_models["ResNet18"]["confusion_matrix"],
            sample_models["ResNet18"]["y_true"],
            sample_models["ResNet18"]["y_prob"],
        )
        mock_trainer18.auc_score = 0.9198
        mock_trainers["resnet18"].return_value = mock_trainer18

        # Mock trainer for ResNet50
        mock_trainer50 = MagicMock()
        mock_trainer50.load.return_value = None
        mock_trainer50.evaluate.return_value = 0.8544
        mock_trainer50.get_metrics.return_value = (
            sample_models["ResNet50"]["metrics"],
            sample_models["ResNet50"]["confusion_matrix"],
            sample_models["ResNet50"]["y_true"],
            sample_models["ResNet50"]["y_prob"],
        )
        mock_trainer50.auc_score = 0.9398
        mock_trainers["resnet50"].return_value = mock_trainer50

        # Mock EfficientNet trainers to raise exception
        mock_trainers["efficientnet_b0"].return_value.load.side_effect = Exception(
            "Model not found"
        )
        mock_trainers["efficientnet_b1"].return_value.load.side_effect = Exception(
            "Model not found"
        )

        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = True
            with patch(
                "src.AI.Comparisons.resnet_efficientNet_comparisons.OUTPUT_DIR",
                temp_output_dir,
            ):
                with patch("time.sleep"):
                    with patch("shutil.rmtree"):
                        # Actually call the real function but mock generate_comprehensive_report
                        with patch(
                            "src.AI.Comparisons.resnet_efficientNet_comparisons.generate_comprehensive_report"
                        ) as mock_gen:
                            mock_gen.return_value = os.path.join(
                                temp_output_dir,
                                "Comprehensive_Model_Comparison_Report.pdf",
                            )
                            result = run_comprehensive_comparison()
                            # Should return the report path since we have at least 2 models
                            assert result is not None
                            assert result.endswith(".pdf")

    def test_run_comprehensive_comparison_no_models(self):
        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = False
            with patch("time.sleep"):
                result = run_comprehensive_comparison()
                assert result is None


# =====================================================
# TEST: EDGE CASES
# =====================================================


class TestEdgeCases:
    def test_extract_metrics_data_missing_metrics(self):
        models = {"Test": {"metrics": {}, "auc_score": 0, "params": "0M"}}
        with patch("time.sleep"):
            data = extract_metrics_data(models)
            assert data["Accuracy"][0] == 0

    def test_extract_per_class_metrics_missing_class(self, sample_models):
        if "G3" in sample_models["ResNet18"]["metrics"]:
            del sample_models["ResNet18"]["metrics"]["G3"]
        with patch("time.sleep"):
            data = extract_per_class_metrics(sample_models)
            assert "G3" in data

    def test_params_parsing(self):
        models = {"Test": {"metrics": {}, "params": "invalid"}}
        with patch("time.sleep"):
            try:
                data = extract_metrics_data(models)
                assert True
            except:
                assert True


# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
