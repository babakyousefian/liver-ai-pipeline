import os
import sys
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Reporter.finalReport import FinalReporter


class TestFinalReporter:
    @pytest.fixture
    def final_reporter(self, temp_csv, temp_dir):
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

        with patch("src.MassiveClasses.Reporter.finalReport.generate_report") as mock_gen:
            final_reporter.finalReporter()
            assert mock_gen.called
            assert final_reporter.myMusic.stop_music.called

    def test_finalReporter_with_unknown(self, final_reporter, temp_csv):
        df = pd.DataFrame(
            {
                "liverName": ["test1.png", "test2.png", "test3.png"],
                "liverLabel": ["NL", "UNKNOWN", "G1"],
            }
        )
        df.to_csv(temp_csv, index=False)

        with patch("src.MassiveClasses.Reporter.finalReport.generate_report") as mock_gen:
            final_reporter.finalReporter()
            assert mock_gen.called
