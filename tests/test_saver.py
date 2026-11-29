import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.SavingData.saver import Save
from src.MassiveClasses.SavingData.saveUnknown import SaveUnknown


class TestSave:
    def test_init(self):
        results = [{"liverName": "test.png", "liverLabel": "NL"}]
        saver = Save(results, "/tmp/test.csv")
        assert saver.results == results
        assert saver.CSV_PATH == "/tmp/test.csv"

    def test_saver(self, temp_csv):
        results = [
            {"liverName": "test1.png", "liverLabel": "NL"},
            {"liverName": "test2.png", "liverLabel": "G1"},
        ]
        saver = Save(results, temp_csv)
        saver.saver()

        df = pd.read_csv(temp_csv)
        assert len(df) == 2
        assert df.iloc[0]["liverName"] == "test1.png"
        assert df.iloc[1]["liverLabel"] == "G1"


class TestSaveUnknown:
    @pytest.fixture
    def save_unknown(self, temp_dir, temp_csv, mock_reader):
        return SaveUnknown(temp_dir, temp_csv, mock_reader)

    def test_init(self, save_unknown):
        assert save_unknown.RAW_DIR is not None
        assert save_unknown.CSV_PATH is not None

    def test_saveUnknownImages(self, save_unknown, temp_csv):
        # ✅ اصلاح: استفاده از patch به جای os.patch
        with patch("src.MassiveClasses.SavingData.saveUnknown.unknown") as mock_unknown:
            save_unknown.saveUnknownImages()
            assert mock_unknown.resolve_unknown_labels.called
            assert mock_unknown.unknownLabels.called
