# tests/test_font_manager.py
# -*- coding: utf-8 -*-
"""
Tests for core/ui/font_manager.py
"""
import pytest


def test_imports():
    from core.ui import font_manager
    assert hasattr(font_manager, "FontSettings")
    assert hasattr(font_manager, "FontManager")


def test_default_settings():
    from core.ui.font_manager import FontSettings
    s = FontSettings()
    assert s.family is not None
    assert s.size > 0


def test_settings_serialization():
    from core.ui.font_manager import FontSettings
    s = FontSettings()
    d = s.to_dict() if hasattr(s, "to_dict") else vars(s)
    assert isinstance(d, dict)


def test_font_manager_init():
    from core.ui.font_manager import FontManager
    fm = FontManager()
    assert fm is not None


def test_list_fonts():
    from core.ui.font_manager import list_available_fonts
    fonts = list_available_fonts()
    assert isinstance(fonts, list)