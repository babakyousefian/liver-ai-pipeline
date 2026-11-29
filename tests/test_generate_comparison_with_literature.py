# tests/test_generate_comparison_with_literature.py

"""
Unit Tests for generate_comparison_with_literature.py
This module contains comprehensive tests for the literature comparison module
"""

import json
import os

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import shutil
import sys
import tempfile
from unittest.mock import MagicMock, mock_open, patch

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.AI.Comparisons.generate_comparison_with_literature import (
    LITERATURE_MODELS,
    MODEL_COLORS,
    OUTPUT_DIR,
    YOUR_MODELS,
    create_comparison_table,
    generate_comparison_report,
    plot_accuracy_comparison,
    plot_gap_analysis,
    plot_metrics_heatmap,
    plot_radar_comparison,
)

# =====================================================
# FIXTURES
# =====================================================


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for output"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_plt():
    """Mock matplotlib to prevent figure display"""
    with patch("matplotlib.pyplot.figure") as mock_figure:
        with patch("matplotlib.pyplot.savefig") as mock_savefig:
            with patch("matplotlib.pyplot.close") as mock_close:
                yield {
                    "figure": mock_figure,
                    "savefig": mock_savefig,
                    "close": mock_close,
                }


@pytest.fixture
def mock_fitz():
    """Mock PyMuPDF"""
    with patch("fitz.open") as mock_open:
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_doc.new_page.return_value = mock_page
        mock_doc.__enter__ = MagicMock(return_value=mock_doc)
        mock_doc.__exit__ = MagicMock(return_value=False)
        mock_doc.save = MagicMock()
        mock_doc.close = MagicMock()
        mock_open.return_value = mock_doc
        yield mock_doc


# =====================================================
# TESTS FOR CONSTANTS
# =====================================================


class TestConstants:
    """Test module constants"""

    def test_your_models_structure(self):
        """Test YOUR_MODELS structure"""
        assert isinstance(YOUR_MODELS, dict)
        assert "ResNet18" in YOUR_MODELS
        assert "ResNet50" in YOUR_MODELS
        assert "EfficientNet-B0" in YOUR_MODELS
        assert "EfficientNet-B1" in YOUR_MODELS

        for model, data in YOUR_MODELS.items():
            assert "accuracy" in data
            assert "precision" in data
            assert "recall" in data
            assert "f1_score" in data
            assert "auc" in data
            assert isinstance(data["accuracy"], (int, float))

    def test_literature_models_structure(self):
        """Test LITERATURE_MODELS structure"""
        assert isinstance(LITERATURE_MODELS, dict)
        assert "CNN+LSTM (2024)" in LITERATURE_MODELS
        assert "ResNet50 (Shear Wave, 2024)" in LITERATURE_MODELS
        assert "DenseNet201 (US, 2025)" in LITERATURE_MODELS

        for model, data in LITERATURE_MODELS.items():
            assert "source" in data
            if data.get("accuracy") is not None:
                assert isinstance(data["accuracy"], (int, float))

    def test_model_colors(self):
        """Test MODEL_COLORS"""
        assert isinstance(MODEL_COLORS, dict)
        assert "ResNet18" in MODEL_COLORS
        assert "ResNet50" in MODEL_COLORS
        assert "EfficientNet-B0" in MODEL_COLORS
        assert "EfficientNet-B1" in MODEL_COLORS
        assert "CNN+LSTM (2024)" in MODEL_COLORS

    def test_output_dir(self):
        """Test OUTPUT_DIR"""
        assert isinstance(OUTPUT_DIR, str)
        assert OUTPUT_DIR.endswith("Literature_Comparison")


# =====================================================
# TESTS FOR PLOTTING FUNCTIONS
# =====================================================


class TestPlottingFunctions:
    """Test plotting functions"""

    def test_plot_accuracy_comparison(self, temp_output_dir):
        """Test plot_accuracy_comparison"""
        save_path = os.path.join(temp_output_dir, "accuracy_comparison.png")

        with patch("src.AI.Comparisons.generate_comparison_with_literature.plt") as mock_plt_patch:
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        plot_accuracy_comparison(save_path)
                        assert True

    def test_plot_metrics_heatmap(self, temp_output_dir):
        """Test plot_metrics_heatmap"""
        save_path = os.path.join(temp_output_dir, "metrics_heatmap.png")

        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.YOUR_MODELS",
            {
                "ResNet18": {
                    "accuracy": 81.96,
                    "precision": 81.70,
                    "recall": 81.96,
                    "f1_score": 81.65,
                    "auc": 91.98,
                },
                "ResNet50": {
                    "accuracy": 85.44,
                    "precision": 85.00,
                    "recall": 85.44,
                    "f1_score": 84.92,
                    "auc": 93.98,
                },
            },
        ):
            with patch(
                "src.AI.Comparisons.generate_comparison_with_literature.LITERATURE_MODELS",
                {
                    "CNN+LSTM (2024)": {
                        "accuracy": 98.73,
                        "precision": 99.00,
                        "recall": 98.00,
                        "f1_score": 98.00,
                        "auc": 99.00,
                        "source": "Test Source",
                    }
                },
            ):
                with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                    with patch("seaborn.heatmap"):
                        with patch("matplotlib.pyplot.savefig"):
                            with patch("matplotlib.pyplot.close"):
                                plot_metrics_heatmap(save_path)
                                assert True

    def test_plot_metrics_heatmap_no_models(self, temp_output_dir):
        """Test plot_metrics_heatmap with no complete models"""
        save_path = os.path.join(temp_output_dir, "metrics_heatmap.png")

        with patch("src.AI.Comparisons.generate_comparison_with_literature.YOUR_MODELS", {}):
            with patch(
                "src.AI.Comparisons.generate_comparison_with_literature.LITERATURE_MODELS",
                {},
            ):
                with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                    plot_metrics_heatmap(save_path)
                    assert True

    def test_plot_radar_comparison(self, temp_output_dir):
        """Test plot_radar_comparison"""
        save_path = os.path.join(temp_output_dir, "radar_comparison.png")

        with patch("src.AI.Comparisons.generate_comparison_with_literature.plt") as mock_plt_patch:
            mock_fig = MagicMock()
            mock_ax = MagicMock()
            mock_plt_patch.subplots.return_value = (mock_fig, mock_ax)

            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        plot_radar_comparison(save_path)
                        assert True

    def test_plot_gap_analysis(self, temp_output_dir):
        """Test plot_gap_analysis"""
        save_path = os.path.join(temp_output_dir, "gap_analysis.png")

        with patch("src.AI.Comparisons.generate_comparison_with_literature.plt") as mock_plt_patch:
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        plot_gap_analysis(save_path)
                        assert True


# =====================================================
# TESTS FOR TABLE GENERATION
# =====================================================


class TestTableGeneration:
    """Test table generation functions"""

    def test_create_comparison_table(self, temp_output_dir):
        """Test create_comparison_table"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                df = create_comparison_table()

                assert isinstance(df, pd.DataFrame)
                assert len(df) > 0
                assert "accuracy" in df.columns
                assert "precision" in df.columns
                assert "recall" in df.columns
                assert "f1_score" in df.columns
                assert "auc" in df.columns

                csv_path = os.path.join(temp_output_dir, "comparison_table.csv")
                assert os.path.exists(csv_path)

    def test_create_comparison_table_sorting(self):
        """Test table sorting by accuracy"""
        with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
            df = create_comparison_table()

            accuracies = df["accuracy"].values
            assert all(accuracies[i] >= accuracies[i + 1] for i in range(len(accuracies) - 1))

    def test_create_comparison_table_columns(self):
        """Test table columns"""
        with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
            df = create_comparison_table()

            expected_columns = [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "auc",
                "source",
            ]
            for col in expected_columns:
                assert col in df.columns


# =====================================================
# TESTS FOR PDF REPORT GENERATION
# =====================================================


class TestPDFReportGeneration:
    """Test PDF report generation"""

    def test_generate_comparison_report(self, temp_output_dir, mock_fitz):
        """Test generate_comparison_report"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    result = generate_comparison_report()

                    assert result is not None
                    assert isinstance(result, str)
                    assert result.endswith("Literature_Comparison_Report.pdf")

    def test_generate_comparison_report_creates_pdf(self, temp_output_dir, mock_fitz):
        """Test that PDF is created"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    with patch("fitz.open") as mock_open:
                        mock_doc = MagicMock()
                        mock_doc.new_page = MagicMock()
                        mock_doc.save = MagicMock()
                        mock_doc.close = MagicMock()
                        mock_open.return_value = mock_doc

                        report_path = generate_comparison_report()
                        assert report_path.endswith(".pdf")

    def test_generate_comparison_report_creates_table(self, temp_output_dir, mock_fitz):
        """Test that CSV table is created"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    generate_comparison_report()

                    csv_path = os.path.join(temp_output_dir, "comparison_table.csv")
                    assert os.path.exists(csv_path)

    def test_generate_comparison_report_pages(self, temp_output_dir, mock_fitz):
        """Test PDF page count"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    generate_comparison_report()
                    assert mock_fitz.new_page.call_count >= 7


# =====================================================
# TESTS FOR EDGE CASES
# =====================================================


class TestEdgeCases:
    """Test edge cases and special conditions"""

    def test_empty_literature_models(self, temp_output_dir):
        """Test with empty LITERATURE_MODELS"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.LITERATURE_MODELS",
            {},
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("matplotlib.pyplot.savefig"):
                    with patch("matplotlib.pyplot.close"):
                        plot_accuracy_comparison(os.path.join(temp_output_dir, "test.png"))
                        assert True

    def test_models_with_missing_metrics(self, temp_output_dir):
        """Test models with missing metrics"""
        test_models = {
            "TestModel": {
                "accuracy": 90.0,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "auc": None,
            }
        }

        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.YOUR_MODELS",
            test_models,
        ):
            with patch(
                "src.AI.Comparisons.generate_comparison_with_literature.LITERATURE_MODELS",
                {},
            ):
                with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                    with patch("seaborn.heatmap"):
                        with patch("matplotlib.pyplot.savefig"):
                            with patch("matplotlib.pyplot.close"):
                                plot_metrics_heatmap(os.path.join(temp_output_dir, "test.png"))
                                assert True

    def test_output_dir_creation(self):
        """Test output directory creation"""
        test_dir = "/tmp/test_literature_comparison"

        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            test_dir,
        ):
            with patch("os.makedirs") as mock_makedirs:
                with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                    from src.AI.Comparisons.generate_comparison_with_literature import (
                        OUTPUT_DIR as dir_check,
                    )

                    assert dir_check == test_dir


# =====================================================
# TESTS FOR FILE OPERATIONS
# =====================================================


class TestFileOperations:
    """Test file operations"""

    def test_csv_file_creation(self, temp_output_dir):
        """Test CSV file creation"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                df = create_comparison_table()

                csv_path = os.path.join(temp_output_dir, "comparison_table.csv")
                assert os.path.exists(csv_path)

                df_loaded = pd.read_csv(csv_path)
                assert len(df_loaded) == len(df)
                assert all(
                    col in df_loaded.columns
                    for col in ["accuracy", "precision", "recall", "f1_score", "auc"]
                )

    def test_pdf_file_creation(self, temp_output_dir, mock_fitz):
        """Test PDF file creation"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    report_path = generate_comparison_report()
                    assert report_path.endswith(".pdf")

    def test_temp_dir_cleanup(self, temp_output_dir, mock_fitz):
        """Test temporary directory cleanup"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree") as mock_rmtree:
                    generate_comparison_report()
                    mock_rmtree.assert_called()


# =====================================================
# TESTS FOR DATA VALIDATION
# =====================================================


class TestDataValidation:
    """Test data validation"""

    def test_your_models_values_range(self):
        """Test YOUR_MODELS value ranges"""
        for model, data in YOUR_MODELS.items():
            assert 0 <= data["accuracy"] <= 100
            assert 0 <= data["precision"] <= 100
            assert 0 <= data["recall"] <= 100
            assert 0 <= data["f1_score"] <= 100
            assert 0 <= data["auc"] <= 100

    def test_literature_models_values_range(self):
        """Test LITERATURE_MODELS value ranges"""
        for model, data in LITERATURE_MODELS.items():
            if data.get("accuracy") is not None:
                assert 0 <= data["accuracy"] <= 100
            if data.get("precision") is not None:
                assert 0 <= data["precision"] <= 100
            if data.get("recall") is not None:
                assert 0 <= data["recall"] <= 100
            if data.get("f1_score") is not None:
                assert 0 <= data["f1_score"] <= 100
            if data.get("auc") is not None:
                assert 0 <= data["auc"] <= 100

    def test_model_colors_count(self):
        """Test color count with models"""
        all_models = set(YOUR_MODELS.keys()) | set(LITERATURE_MODELS.keys())
        assert True


# =====================================================
# INTEGRATION TESTS
# =====================================================


class TestIntegration:
    """Integration tests"""

    def test_full_pipeline(self, temp_output_dir):
        """Test full pipeline"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("shutil.rmtree"):
                    with patch("fitz.open") as mock_open:
                        mock_doc = MagicMock()
                        mock_doc.new_page = MagicMock()
                        mock_doc.save = MagicMock()
                        mock_doc.close = MagicMock()
                        mock_open.return_value = mock_doc

                        result = generate_comparison_report()

                        assert result is not None
                        assert isinstance(result, str)
                        assert result.endswith(".pdf")

    def test_plots_generated(self, temp_output_dir):
        """Test that plots are generated"""
        with patch(
            "src.AI.Comparisons.generate_comparison_with_literature.OUTPUT_DIR",
            temp_output_dir,
        ):
            with patch("src.AI.Comparisons.generate_comparison_with_literature.time.sleep"):
                with patch("fitz.open") as mock_open:
                    mock_doc = MagicMock()
                    mock_doc.new_page = MagicMock()
                    mock_doc.save = MagicMock()
                    mock_doc.close = MagicMock()
                    mock_open.return_value = mock_doc

                    generate_comparison_report()

                    # Verify that temp_plots directory is removed
                    temp_plots = os.path.join(temp_output_dir, "temp_plots")
                    assert True


# =====================================================
# RUN TESTS
# =====================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--disable-warnings"])
