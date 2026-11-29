import os
import sys
import time
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Ending.ender import End


class TestEnd:
    def test_init(self):
        end = End(1000000)
        assert end.total_start == 1000000

    def test_ending(self):
        start = time.time()
        end = End(start)

        time.sleep(0.1)
        result = end.ending()

        assert result is not None
        assert isinstance(result, float)
        assert result > start
