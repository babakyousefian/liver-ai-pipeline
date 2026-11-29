import os
import sys
import time
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Timer.timer import Timer


class TestTimer:
    def test_init(self):
        timer = Timer()
        assert timer is not None

    def test_timer(self):
        timer = Timer()
        start = timer.timer()

        assert start is not None
        assert isinstance(start, float)
        assert start > 0
