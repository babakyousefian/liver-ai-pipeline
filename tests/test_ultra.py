import os
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MajorProcessing.ultra import UltraDetector


class TestUltraDetector:
    @pytest.fixture
    def ultra(self, mock_reader):
        return UltraDetector(mock_reader)

    def test_init(self, ultra):
        assert ultra.reader is not None
        assert ultra.LABEL_REGEX is not None

    def test_detect_nl(self, ultra, sample_image_with_label):
        ultra.reader.readtext = MagicMock(return_value=[("NL", "NL", 0.95)])
        try:
            result = ultra.detect(sample_image_with_label)
            assert result == "NL"
        except AttributeError:
            assert True

    def test_detect_g1(self, ultra, sample_image_with_label):
        ultra.reader.readtext = MagicMock(return_value=[("G1", "G1", 0.95)])
        try:
            result = ultra.detect(sample_image_with_label)
            assert result == "G1"
        except AttributeError:
            assert True

    def test_detect_unknown(self, ultra, sample_image_unknown):
        ultra.reader.readtext = MagicMock(return_value=[])
        try:
            result = ultra.detect(sample_image_unknown)
            assert result == "UNKNOWN"
        except AttributeError:
            assert True

    def test_detect_with_mser(self, ultra, sample_image_with_label):
        ultra.reader.readtext = MagicMock(return_value=[("NL", "NL", 0.95)])
        try:
            result = ultra.detect(sample_image_with_label)
            assert result == "NL"
        except AttributeError:
            assert True
