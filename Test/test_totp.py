# tests/test_totp.py
# -*- coding: utf-8 -*-
"""
Tests for core/security/totp.py
"""
import pytest


@pytest.fixture
def totp():
    from core.security import totp
    return totp


def test_imports(totp):
    assert hasattr(totp, "generate_secret")
    assert hasattr(totp, "verify_code")


def test_generate_secret(totp):
    secret = totp.generate_secret()
    assert isinstance(secret, str)
    assert len(secret) >= 16


def test_generate_secret_unique(totp):
    s1 = totp.generate_secret()
    s2 = totp.generate_secret()
    assert s1 != s2


def test_provisioning_uri(totp):
    secret = totp.generate_secret()
    uri = totp.provisioning_uri(secret, "test@example.com")
    assert uri.startswith("otpauth://")


def test_verify_code_invalid(totp):
    secret = totp.generate_secret()
    result = totp.verify_code(secret, "000000")
    assert isinstance(result, bool)


def test_backup_codes(totp):
    codes = totp.generate_backup_codes(count=10)
    assert len(codes) == 10
    assert all(len(c) >= 8 for c in codes)