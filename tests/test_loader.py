import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.LoadFiles.loader import Loader


class TestLoader:
    @pytest.fixture
    def temp_image_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # ایجاد فایل‌های تصویر نمونه
            for i in range(3):
                with open(os.path.join(tmpdir, f"image{i}.png"), "w") as f:
                    f.write("fake image")
            with open(os.path.join(tmpdir, "not_image.txt"), "w") as f:
                f.write("text file")
            yield tmpdir

    def test_init(self, temp_image_dir):
        loader = Loader(temp_image_dir)
        assert loader.INPUT_DIR == temp_image_dir

    def test_loadSomeFiles(self, temp_image_dir):
        loader = Loader(temp_image_dir)
        files = loader.loadSomeFiles()

        assert len(files) == 3
        assert all(f.endswith((".png", ".jpg", ".jpeg")) for f in files)
        assert "not_image.txt" not in files

    def test_loadSomeFiles_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = Loader(tmpdir)
            files = loader.loadSomeFiles()
            assert files == []

    def test_loadSomeFiles_jpg(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "test.jpg"), "w") as f:
                f.write("fake")
            loader = Loader(tmpdir)
            files = loader.loadSomeFiles()
            assert "test.jpg" in files
