import json
import os
import sys
import tempfile
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Reporter.finalReport import FinalReporter
from src.MassiveClasses.Reporter.reportBeforeCrop import ReportBC


class TestReportBC:
    def test_init(self, temp_csv, temp_json):
        report = ReportBC(temp_csv, temp_json)
        assert report.CSV_PATH == temp_csv
        assert report.JSON_PATH == temp_json

    def test_reporterForBC(self, temp_csv, temp_json):
        # ایجاد داده تست
        df = pd.DataFrame(
            {
                "liverName": ["test1.png", "test2.png", "test3.png"],
                "liverLabel": ["NL", "UNKNOWN", "G1"],
            }
        )
        df.to_csv(temp_csv, index=False)

        report = ReportBC(temp_csv, temp_json)
        report.reporterForBC()

        # چک کردن JSON
        with open(temp_json, "r") as f:
            data = json.load(f)
            assert "test2.png" in data

    def test_reporterForBC_no_unknown(self, temp_csv, temp_json):
        df = pd.DataFrame({"liverName": ["test1.png", "test2.png"], "liverLabel": ["NL", "G1"]})
        df.to_csv(temp_csv, index=False)

        report = ReportBC(temp_csv, temp_json)
        report.reporterForBC()

        with open(temp_json, "r") as f:
            data = json.load(f)
            assert data == []


class TestFinalReporter:
    @pytest.fixture
    def final_reporter(self, temp_csv, temp_dir, temp_json):
        # ایجاد فایل PDF موقت
        pdf_path = os.path.join(temp_dir, "report.pdf")

        myMusic = MagicMock()

        return FinalReporter(
            CSV_PATH=temp_csv,
            FINAL_REPORTS=pdf_path,
            total_start=1000000,
            total_end=1000100,
            files=["test1.png", "test2.png"],
            myMusic=myMusic,
        )

    def test_init(self, final_reporter):
        assert final_reporter.CSV_PATH is not None
        assert final_reporter.FINAL_REPORTS is not None

    def test_finalReporter(self, final_reporter, temp_csv):
        df = pd.DataFrame({"liverName": ["test1.png", "test2.png"], "liverLabel": ["NL", "G1"]})
        df.to_csv(temp_csv, index=False)

        final_reporter.finalReporter()

        # چک کردن اینکه PDF ساخته شده
        assert os.path.exists(final_reporter.FINAL_REPORTS)

        # چک کردن اینکه music متوقف شده
        assert final_reporter.myMusic.stop_music.called
