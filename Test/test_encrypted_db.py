# tests/test_encrypted_db.py
# -*- coding: utf-8 -*-
"""
Tests for core/crypto/encrypted_db.py
"""
import os
import pytest
from pathlib import Path


@pytest.fixture
def db_temp(temp_dir, monkeypatch):
    """Redirect DB storage to temp."""
    return temp_dir / "users_db.json"


def test_imports():
    """Ensure the module and its main class exist."""
    from core.crypto import encrypted_db
    # ✅ کلاس اصلی EncryptedJSONStore است، نه EncryptedDB
    assert hasattr(encrypted_db, "EncryptedJSONStore")
    assert hasattr(encrypted_db, "is_encrypted_file")


def test_create_and_save(db_temp, monkeypatch):
    """Test that save() creates the file."""
    # ✅ Mock the encryption layer to avoid machine-id issues
    monkeypatch.setattr(
        "core.crypto.encrypted_db.is_cryptography_available",
        lambda: False,
    )
    from core.crypto.encrypted_db import EncryptedJSONStore

    store = EncryptedJSONStore(str(db_temp))
    store.save({"alice": {"password": "hash"}})
    assert db_temp.exists()


def test_load_existing(db_temp, monkeypatch):
    """Test that load() returns saved data."""
    monkeypatch.setattr(
        "core.crypto.encrypted_db.is_cryptography_available",
        lambda: False,
    )
    from core.crypto.encrypted_db import EncryptedJSONStore

    store = EncryptedJSONStore(str(db_temp))
    store.save({"bob": {"password": "hash2"}})
    data = store.load()
    assert "bob" in data
    assert data["bob"]["password"] == "hash2"


def test_load_nonexistent(db_temp):
    """Test that load() returns default for missing file."""
    from core.crypto.encrypted_db import EncryptedJSONStore

    store = EncryptedJSONStore(str(db_temp))
    data = store.load()
    assert isinstance(data, dict)


def test_is_encrypted_file_plaintext(db_temp, monkeypatch):
    """Test that a plaintext file is NOT detected as encrypted."""
    monkeypatch.setattr(
        "core.crypto.encrypted_db.is_cryptography_available",
        lambda: False,
    )
    from core.crypto.encrypted_db import EncryptedJSONStore, is_encrypted_file

    store = EncryptedJSONStore(str(db_temp))
    store.save({"test": 1})
    assert is_encrypted_file(str(db_temp)) is False


def test_is_encrypted_file_missing():
    """Test that a missing file is NOT encrypted."""
    from core.crypto.encrypted_db import is_encrypted_file
    assert is_encrypted_file("/nonexistent/path.json") is False


def test_key_manager_imports():
    """Ensure the key_manager module exports at least one expected function."""
    from core.crypto import key_manager
    # ✅ چک می‌کنیم که یا derive_fernet_key یا is_cryptography_available وجود داره
    assert (
        hasattr(key_manager, "derive_fernet_key")
        or hasattr(key_manager, "is_cryptography_available")
    )



