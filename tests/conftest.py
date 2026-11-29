import json
import os
import tempfile

# =============== SILENCE ALL WARNINGS ===============
import warnings
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")


@pytest.fixture(scope="session")
def sample_image():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    return img


@pytest.fixture(scope="session")
def sample_image_with_label():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (40, 40), (90, 70), (50, 200, 50), -1)
    return img


@pytest.fixture(scope="session")
def sample_image_unknown():
    return np.ones((200, 200, 3), dtype=np.uint8) * 255


@pytest.fixture
def temp_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("liverName,liverLabel\n")
        f.write("Liver001.png,NL\n")
        f.write("Liver002.png,UNKNOWN\n")
        f.write("Liver003.png,G1\n")
        return f.name


@pytest.fixture
def temp_json():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(["Liver002.png"], f)
        return f.name


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def mock_reader():
    reader = MagicMock()
    reader.readtext = MagicMock(return_value=[("NL", "NL", 0.95)])
    return reader


@pytest.fixture
def mock_reader_unknown():
    reader = MagicMock()
    reader.readtext = MagicMock(return_value=[])
    return reader


@pytest.fixture
def label_regex():
    import re

    return re.compile(r"\b(NL|G[1-4])\b")


# ✅ اضافه کردن fixture برای temp_dir با scope session
@pytest.fixture(scope="session")
def session_temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir
