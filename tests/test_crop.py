import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.cropping.crop import Crop


class TestCrop:
    @pytest.fixture
    def crop(self, temp_dir, mock_reader, label_regex):
        image_cache = {
            "test1.png": np.ones((200, 200, 3), dtype=np.uint8) * 255,
            "test2.png": np.ones((200, 200, 3), dtype=np.uint8) * 255,
        }

        return Crop(
            image_cache=image_cache,
            RAW_DIR=os.path.join(temp_dir, "raw"),
            OUTPUT_DIR=os.path.join(temp_dir, "output"),
            INPUT_DIR=temp_dir,
            files=["test1.png", "test2.png"],
            reader=mock_reader,
            LABEL_REGEX=label_regex,
        )

    def test_init(self, crop):
        assert crop.image_cache is not None
        assert crop.RAW_DIR is not None
        assert crop.OUTPUT_DIR is not None

    def test_cropper(self, crop):
        os.makedirs(crop.RAW_DIR, exist_ok=True)
        os.makedirs(crop.OUTPUT_DIR, exist_ok=True)

        crop.cropper()

        assert len(os.listdir(crop.RAW_DIR)) == 2
        assert len(os.listdir(crop.OUTPUT_DIR)) == 2

    def test__crop_image(self, crop):
        img = np.ones((200, 200, 3), dtype=np.uint8) * 255
        crop.img = img
        # ✅ استفاده از name mangling برای دسترسی به متد خصوصی
        result = crop._Crop__crop_image()

        expected_h = 200 - int(0.15 * 200) - int(0.10 * 200)
        expected_w = 200 - int(0.08 * 200) - int(0.18 * 200)

        assert result.shape[0] == expected_h
        assert result.shape[1] == expected_w

    def test_gamma_correction(self, crop):
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        crop.img = img
        result = crop.gamma_correction()

        assert result is not None
        assert result.shape == img.shape
