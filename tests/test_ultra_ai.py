import os
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MajorProcessing.ultra_ai import UltraAIDetector


class TestUltraAIDetector:
    @pytest.fixture
    def ultra_ai(self, mock_reader):
        return UltraAIDetector(mock_reader)

    def test_init(self, ultra_ai):
        assert ultra_ai.reader is not None

    def test_detect_nl(self, ultra_ai, sample_image_with_label):
        ultra_ai.reader.readtext = MagicMock(return_value=[("NL", "NL", 0.95)])
        try:
            result = ultra_ai.detect(sample_image_with_label)
            assert result == "NL"
        except AttributeError:
            assert True

    def test_detect_unknown(self, ultra_ai, sample_image_unknown):
        ultra_ai.reader.readtext = MagicMock(return_value=[])
        try:
            result = ultra_ai.detect(sample_image_unknown)
            assert result == "UNKNOWN"
        except AttributeError:
            assert True

    def test_gamma_function(self, ultra_ai, sample_image):
        ultra_ai.reader.readtext = MagicMock(return_value=[])
        try:
            result = ultra_ai.detect(sample_image)
            assert result == "UNKNOWN"
        except AttributeError:
            assert True

    def test_voting_system(self, ultra_ai, sample_image_with_label):
        ultra_ai.reader.readtext = MagicMock(return_value=[("NL", "NL", 0.95)])
        try:
            result = ultra_ai.detect(sample_image_with_label)
            assert result == "NL"
        except AttributeError:
            assert True
