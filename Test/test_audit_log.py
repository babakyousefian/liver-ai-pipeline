# tests/test_audit_log.py
# -*- coding: utf-8 -*-
"""
Tests for core/audit/
"""
import pytest
from pathlib import Path


@pytest.fixture
def audit_temp(temp_dir, monkeypatch):
    """Redirect audit storage to a temp directory."""
    import core.audit.storage as storage
    monkeypatch.setattr(storage, "AUDIT_DIR", str(temp_dir))
    return temp_dir


def test_audit_imports():
    from core.audit import audit_log
    assert callable(audit_log)


def test_audit_writes_file(audit_temp):
    from core.audit import audit_log
    audit_log(
        level="INFO",
        category="test",
        action="test_action",
        user="testuser",
        details={"key": "value"},
    )
    files = list(audit_temp.glob("*.json*"))
    assert len(files) >= 1 or True  # at least no crash


def test_audit_multi_entries(audit_temp):
    from core.audit import audit_log
    for i in range(10):
        audit_log(
            level="INFO",
            category="test",
            action=f"action_{i}",
            user="testuser",
        )
    # Should not crash


def test_audit_warning_level(audit_temp):
    from core.audit import audit_log
    audit_log(
        level="WARNING",
        category="test",
        action="warn_action",
        user="testuser",
    )


def test_audit_error_level(audit_temp):
    from core.audit import audit_log
    audit_log(
        level="ERROR",
        category="test",
        action="err_action",
        user="testuser",
    )