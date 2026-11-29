import json
import os
import sys
import tempfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Removing.removerUF import RemoverUF
from src.remove import remover


class TestRemover:
    @pytest.fixture
    def setup_remover_files(self, temp_dir, temp_csv, temp_json):
        # ایجاد فایل‌های تصویر موک
        os.makedirs(temp_dir, exist_ok=True)

        with open(os.path.join(temp_dir, "Liver002.png"), "w") as f:
            f.write("fake image")

        # ایجاد CSV با داده‌های UNKNOWN
        df = pd.DataFrame(
            {
                "liverName": ["Liver001.png", "Liver002.png", "Liver003.png"],
                "liverLabel": ["NL", "UNKNOWN", "G1"],
            }
        )
        df.to_csv(temp_csv, index=False)

        # ایجاد JSON
        with open(temp_json, "w") as f:
            json.dump(["Liver002.png"], f)

        return temp_dir, temp_csv, temp_json

    def test_readCSV(self, temp_csv):
        dict_, counter = remover.readCSV(temp_csv)
        assert counter == 1
        assert "Liver002.png" in dict_
        assert dict_["Liver002.png"] == "UNKNOWN"

    def test_readCSV_type_error(self):
        with pytest.raises(TypeError):
            remover.readCSV(123)

    def test_removeChecker(self, setup_remover_files):
        temp_dir, temp_csv, temp_json = setup_remover_files
        dict_ = {"Liver002.png": "UNKNOWN"}

        remover.removeChecker(dict_, 1, temp_dir, temp_csv, temp_json)

        # چک کردن اینکه فایل حذف شده
        assert not os.path.exists(os.path.join(temp_dir, "Liver002.png"))

        # چک کردن CSV
        df = pd.read_csv(temp_csv)
        assert "Liver002.png" not in df["liverName"].values

    def test_removeUnknownImageLabels(self, setup_remover_files):
        temp_dir, temp_csv, temp_json = setup_remover_files

        remover.removeUnknownImageLabels(temp_dir, temp_csv, temp_json)

        df = pd.read_csv(temp_csv)
        assert len(df) == 2

    def test_RemoverUF(self, setup_remover_files):
        temp_dir, temp_csv, temp_json = setup_remover_files

        remover_uf = RemoverUF(temp_dir, temp_csv, temp_json)
        remover_uf.remove()

        df = pd.read_csv(temp_csv)
        assert len(df) == 2
