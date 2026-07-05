"""Tests for the provider profile registration."""

from __future__ import annotations

import importlib

import pytest


def test_profile_importable():
    """The plugin __init__ should import without side effects beyond registration."""
    mod = importlib.import_module("__init__")
    assert hasattr(mod, "claude_code")
    assert mod.claude_code.name == "claude-code"


def test_profile_fields():
    mod = importlib.import_module("__init__")
    profile = mod.claude_code
    assert profile.auth_type == "external_process"
    assert profile.api_mode == "chat_completions"
    assert profile.base_url == "claude-code://local"
    assert profile.env_vars == ()


def test_fetch_models_returns_none():
    """No live catalog — the claude CLI handles model discovery."""
    mod = importlib.import_module("__init__")
    assert mod.claude_code.fetch_models() is None


def test_fallback_models_present():
    mod = importlib.import_module("__init__")
    models = mod.claude_code.fallback_models
    assert "fable" in models
    assert "opus" in models
    assert "sonnet" in models
    assert "haiku" in models


def test_register_entry_point_callable():
    mod = importlib.import_module("__init__")
    assert callable(mod.register)
