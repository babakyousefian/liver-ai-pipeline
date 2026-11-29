import json
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.unknownChecker import unknown


class TestUnknown:
    @pytest.fixture
    def setup_unknown(self, temp_dir, temp_csv, temp_json, mock_reader):
        import cv2
        import numpy as np

        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        cv2.imwrite(os.path.join(temp_dir, "test_unknown.png"), img)

        df = pd.DataFrame({"liverName": ["test_unknown.png"], "liverLabel": ["UNKNOWN"]})
        df.to_csv(temp_csv, index=False)

        return temp_dir, temp_csv, temp_json, mock_reader

    @patch("src.unknownChecker.unknown.unknownNumber")
    @patch("src.unknownChecker.unknown.unknownName")
    @patch("src.unknownChecker.unknown.generateJson")
    @patch("src.unknownChecker.unknown.readJson")
    def test_unknownLabels(self, mock_read, mock_generate, mock_name, mock_number):
        unknown.unknownLabels()

        assert mock_number.called
        assert mock_name.called
        assert mock_generate.called
        assert mock_read.called

    def test_unknownNumber(self, temp_csv):
        import src.unknownChecker.unknown as unknown_mod

        unknown_mod.input_csv = temp_csv

        df = pd.DataFrame(
            {
                "liverName": ["test1.png", "test2.png", "test3.png"],
                "liverLabel": ["NL", "UNKNOWN", "G1"],
            }
        )
        df.to_csv(temp_csv, index=False)

        unknown.unknownNumber()
        assert True

    def test_unknownName(self, temp_csv):
        import src.unknownChecker.unknown as unknown_mod

        unknown_mod.input_csv = temp_csv

        df = pd.DataFrame(
            {
                "liverName": ["test1.png", "test2.png", "test3.png"],
                "liverLabel": ["NL", "UNKNOWN", "G1"],
            }
        )
        df.to_csv(temp_csv, index=False)

        result = unknown.unknownName()
        assert "test2.png" in result
        assert len(result) == 1

    def test_generateJson(self):
        """تست generateJson با مسیر مشخص"""
        import src.unknownChecker.unknown as unknown_mod

        # ✅ ایجاد فایل JSON موقت با مسیر مشخص
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json_path = f.name

        # ✅ ذخیره مسیر در ماژول
        original_json = unknown_mod.jsonAddress
        unknown_mod.jsonAddress = json_path

        try:
            # ✅ اجرای تابع
            unknown.generateJson(["test1.png", "test2.png"])

            # ✅ خوندن فایل JSON
            with open(json_path, "r") as f:
                data = json.load(f)
                assert "test1.png" in data
                assert "test2.png" in data
                assert len(data) == 2

        finally:
            # ✅ برگردوندن مسیر اصلی
            unknown_mod.jsonAddress = original_json
            # ✅ پاک کردن فایل موقت
            if os.path.exists(json_path):
                os.unlink(json_path)

    def test_generateJson_type_error(self):
        with pytest.raises(TypeError):
            unknown.generateJson("not a list")

    def test_readJson(self, temp_json):
        with open(temp_json, "w") as f:
            json.dump(["test1.png"], f)

        unknown.readJson(temp_json)
        assert True

    def test_readJson_empty(self, temp_json):
        unknown.readJson(temp_json)
        assert True
