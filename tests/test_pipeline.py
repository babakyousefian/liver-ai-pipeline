import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MajorProcessing.pipeline import Pipeline


class TestPipeline:
    @pytest.fixture
    def pipeline(self, temp_dir):
        # ✅ ایجاد فایل CSV موقت با داده
        csv_path = os.path.join(temp_dir, "labels.csv")
        df = pd.DataFrame({"liverName": ["test1.png", "test2.png"], "liverLabel": ["NL", "G1"]})
        df.to_csv(csv_path, index=False)

        # ✅ پچ کردن مسیرهای CSV
        with patch("src.MajorProcessing.pipeline.CSV_PATH", csv_path):
            with patch("src.MajorProcessing.pipeline.Detection") as mock_det:
                mock_det.return_value.detect_full_pipeline.return_value = "NL"
                mock_det.return_value.crop_image.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )
                mock_det.return_value.remove_label.return_value = (
                    np.ones((100, 100, 3), dtype=np.uint8) * 255
                )
                yield Pipeline()

    @patch("src.MajorProcessing.pipeline.Loader")
    @patch("src.MajorProcessing.pipeline.Music")
    @patch("src.MajorProcessing.pipeline.Save")
    @patch("src.MajorProcessing.pipeline.SaveUnknown")
    @patch("src.MajorProcessing.pipeline.ReportBC")
    @patch("src.MajorProcessing.pipeline.RemoverUF")
    @patch("src.MajorProcessing.pipeline.End")
    @patch("src.MajorProcessing.pipeline.FinalReporter")
    def test_run(
        self,
        mock_final,
        mock_end,
        mock_remover,
        mock_reportbc,
        mock_saveunknown,
        mock_save,
        mock_music,
        mock_loader,
        pipeline,
    ):
        mock_loader.return_value.loadSomeFiles.return_value = ["test1.png", "test2.png"]

        # ✅ پچ کردن csv_path برای جلوگیری از خطای EmptyDataError
        with patch("src.MajorProcessing.pipeline.pd.read_csv") as mock_read:
            mock_read.return_value = pd.DataFrame(
                {"liverName": ["test1.png", "test2.png"], "liverLabel": ["NL", "G1"]}
            )
            pipeline.run()

        assert mock_music.return_value.play_music.called
        assert mock_loader.return_value.loadSomeFiles.called
        assert mock_save.return_value.saver.called
        assert mock_saveunknown.return_value.saveUnknownImages.called
        assert mock_reportbc.return_value.reporterForBC.called
        assert mock_remover.return_value.remove.called
        assert mock_end.return_value.ending.called
        assert mock_final.return_value.finalReporter.called

    def test_pipeline_init(self):
        with patch("src.MajorProcessing.pipeline.Detection") as mock_det:
            p = Pipeline()
            assert p.detector is not None
