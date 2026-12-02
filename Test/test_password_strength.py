# tests/test_password_strength.py
# -*- coding: utf-8 -*-
"""
Tests for core/security/password_strength.py
"""
import pytest


@pytest.fixture
def calc():
    from core.security.password_strength import calculate_strength
    return calculate_strength


def test_very_weak(calc):
    r = calc("a")
    assert r["level"] <= 1
    assert r["score"] < 30


def test_weak(calc):
    r = calc("abcdef")
    assert r["score"] < 50


def test_medium(calc):
    r = calc("Abcd1234")
    assert 30 <= r["score"] <= 80


def test_strong(calc):
    r = calc("Abcd1234!@#$")
    assert r["score"] >= 50


def test_very_strong(calc):
    r = calc("X9!kL2@mN#pQ4$zR")
    assert r["score"] >= 70


def test_empty_password(calc):
    r = calc("")
    assert r["score"] == 0


def test_long_password(calc):
    r = calc("A" * 100 + "b" * 100 + "1" * 100 + "!" * 100)
    assert r["score"] > 0


def test_all_common_password(calc):
    r = calc("password")
    assert r["score"] < 40


def test_has_sequences(calc):
    r = calc("abcdef123456")
    assert "sequence" in r.get("hints", []) or r["score"] < 70


def test_has_repeats(calc):
    r = calc("aaaa1111bbbb")
    assert "repeat" in r.get("hints", []) or r["score"] < 80