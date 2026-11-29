import os
import sys
import tempfile
import time
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MajorProcessing.pipeline import Pipeline


class TestPipelineExtra:
    @pytest.fixture
    def pipeline_with_data(self, temp_dir):
        """ایجاد Pipeline با داده‌های واقعی"""
        # ایجاد دایرکتوری‌ها
        input_dir = os.path.join(temp_dir, "input")
        os.makedirs(input_dir, exist_ok=True)

        # ایجاد تصاویر تست
        for i in range(3):
            img = np.ones((200, 200, 3), dtype=np.uint8) * 255
            cv2.rectangle(img, (50, 50), (100, 80), (0, 200, 0), -1)
            cv2.imwrite(os.path.join(input_dir, f"test{i}.png"), img)

        # پچ کردن مسیرها
        with patch("src.MajorProcessing.pipeline.INPUT_DIR", input_dir):
            with patch("src.MajorProcessing.pipeline.Detection") as mock_det:
                mock_det.return_value.detect_full_pipeline.return_value = "NL"
                mock_det.return_value.crop_image.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )
                mock_det.return_value.remove_label.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )
                yield Pipeline()

    def test_pipeline_with_real_data(self, pipeline_with_data, temp_dir):
        """تست Pipeline با داده‌های واقعی"""
        # پچ کردن مسیرهای CSV و JSON
        csv_path = os.path.join(temp_dir, "labels.csv")
        json_path = os.path.join(temp_dir, "unknown.json")

        with patch("src.MajorProcessing.pipeline.CSV_PATH", csv_path):
            with patch("src.MajorProcessing.pipeline.JSON_PATH", json_path):
                with patch("src.MajorProcessing.pipeline.Music") as mock_music:
                    with patch("src.MajorProcessing.pipeline.FinalReporter") as mock_reporter:
                        pipeline_with_data.run()

                        # چک کردن اینکه CSV ساخته شده
                        assert os.path.exists(csv_path)

    def test_pipeline_unknown_resolution(self, temp_dir):
        """تست resolution UNKNOWN در Pipeline"""
        csv_path = os.path.join(temp_dir, "labels.csv")

        # ایجاد CSV با داده‌های UNKNOWN
        df = pd.DataFrame(
            {
                "liverName": ["test1.png", "test2.png"],
                "liverLabel": ["UNKNOWN", "UNKNOWN"],
            }
        )
        df.to_csv(csv_path, index=False)

        with patch("src.MajorProcessing.pipeline.CSV_PATH", csv_path):
            with patch("src.MajorProcessing.pipeline.Detection") as mock_det:
                mock_det.return_value.detect_ultra.return_value = "NL"
                mock_det.return_value.detect_ultra_ai.return_value = "G1"
                mock_det.return_value.crop_image.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )
                mock_det.return_value.remove_label.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )

                with patch("src.MajorProcessing.pipeline.Loader") as mock_loader:
                    mock_loader.return_value.loadSomeFiles.return_value = [
                        "test1.png",
                        "test2.png",
                    ]
                    with patch("src.MajorProcessing.pipeline.Music"):
                        with patch("src.MajorProcessing.pipeline.Save"):
                            with patch("src.MajorProcessing.pipeline.SaveUnknown"):
                                with patch("src.MajorProcessing.pipeline.ReportBC"):
                                    with patch("src.MajorProcessing.pipeline.RemoverUF"):
                                        with patch("src.MajorProcessing.pipeline.End") as mock_end:
                                            mock_end.return_value.ending.return_value = time.time()
                                            with patch(
                                                "src.MajorProcessing.pipeline.FinalReporter"
                                            ):
                                                pipeline = Pipeline()
                                                pipeline.run()
