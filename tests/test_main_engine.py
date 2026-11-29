import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MajorProcessing.main_engine import PreProcessingImage


class TestMainEngine:
    @pytest.fixture
    def pre_processor(self):
        with patch("src.MajorProcessing.main_engine.Pipeline") as mock_pipe:
            return PreProcessingImage()

    def test_init(self, pre_processor):
        assert pre_processor.pipeline is not None

    def test_repr(self, pre_processor):
        assert repr(pre_processor) == "PreProcessingImage()"

    def test_str(self, pre_processor):
        assert str(pre_processor) == "Liver AI PreProcessing Pipeline"

    def test_runPreProcessor(self, pre_processor):
        pre_processor.runPreProcessor()
        assert pre_processor.pipeline.run.called
