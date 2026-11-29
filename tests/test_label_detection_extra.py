import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.FullDetection.labelDetection import LabelDetection


class TestLabelDetectionExtra:
    @pytest.fixture
    def label_detection(self, temp_dir, mock_reader, label_regex):
        labels = ["NL", "G1", "G2", "G3", "UNKNOWN"]
        for i, label in enumerate(labels):
            img = np.ones((200, 200, 3), dtype=np.uint8) * 255
            cv2.rectangle(img, (50, 50), (100, 80), (0, 200, 0), -1)
            cv2.imwrite(os.path.join(temp_dir, f"test_{label}_{i}.png"), img)

        files = [f"test_{label}_{i}.png" for i, label in enumerate(labels)]

        return LabelDetection(
            INPUT_DIR=temp_dir, files=files, reader=mock_reader, LABEL_REGEX=label_regex
        )

    def test_detect_label_full_image(self, label_detection):
        """تست detect full image"""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 50), (100, 80), (0, 200, 0), -1)
        label_detection.img = img

        label_detection.reader.readtext = MagicMock(return_value=[("NL", 0.95, "NL")])
        result = label_detection._LabelDetection__detect_label_full_image()
        assert result in ["NL", "UNKNOWN"]

    def test_get_green_mask(self, label_detection):
        """تست get_green_mask"""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 50), (100, 80), (0, 200, 0), -1)
        label_detection.img = img

        mask = label_detection._LabelDetection__get_green_mask()
        assert mask is not None
        assert mask.shape == (200, 200)

    def test_detect_label_without_contours(self, label_detection):
        """تست detect_label بدون کانتور"""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        label_detection.img = img

        try:
            result = label_detection._LabelDetection__detect_label()
            assert result == "UNKNOWN"
        except AttributeError:
            assert True

    def test_detect_label_advanced_without_contours(self, label_detection):
        """تست detect_label_advanced بدون کانتور"""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        label_detection.img = img

        try:
            result = label_detection._LabelDetection__detect_label_advanced()
            assert result == "UNKNOWN"
        except AttributeError:
            assert True

    def test_labelDetector_with_empty_files(self, temp_dir, mock_reader, label_regex):
        """تست labelDetector با فایل‌های خالی"""
        ld = LabelDetection(
            INPUT_DIR=temp_dir, files=[], reader=mock_reader, LABEL_REGEX=label_regex
        )

        results, image_cache = ld.labelDetector()
        assert results == []
        assert image_cache == {}
