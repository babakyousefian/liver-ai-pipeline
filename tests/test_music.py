import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.MassiveClasses.Audio.music import Music


class TestMusic:
    @pytest.fixture
    def music_file(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"fake mp3 data")
            return f.name

    def test_init(self, music_file):
        music = Music(music_file)
        assert music.MUSIC_PATH == music_file

    @patch("src.MassiveClasses.Audio.music.pygame")
    def test_play_music(self, mock_pygame, music_file):
        music = Music(music_file)
        music.play_music()

        assert mock_pygame.mixer.init.called
        # ✅ اصلاح: استفاده از assert_called_once_with به جای called_with
        mock_pygame.mixer.music.load.assert_called_once_with(music_file)
        mock_pygame.mixer.music.play.assert_called_once_with(-1)

    @patch("src.MassiveClasses.Audio.music.pygame")
    def test_stop_music(self, mock_pygame, music_file):
        music = Music(music_file)
        music.stop_music()

        assert mock_pygame.mixer.music.stop.called
        assert mock_pygame.mixer.quit.called

    @patch("src.MassiveClasses.Audio.music.pygame")
    def test_play_music_exception(self, mock_pygame, music_file):
        mock_pygame.mixer.init.side_effect = Exception("Mock error")
        music = Music(music_file)
        music.play_music()  # نباید کرش کنه
        assert True
