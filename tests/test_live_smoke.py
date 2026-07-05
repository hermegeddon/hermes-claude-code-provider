"""Live integration smoke test for the Claude Code provider.

These tests are skipped unless the ``claude`` CLI binary is available on PATH.
They make real (cheap) subscription requests and verify the end-to-end flow.

Run explicitly: ``pytest tests/test_live_smoke.py -v --no-header``
"""

from __future__ import annotations

import json
import shutil

import pytest

import claude_code_client as ccc

HAS_CLAUDE = shutil.which("claude") is not None
pytestmark = pytest.mark.skipif(not HAS_CLAUDE, reason="claude CLI not on PATH")


def test_live_haiku_simple_query():
    """End-to-end: a simple query through the real claude binary."""
    client = ccc.ClaudeCodeClient()
    completion = client.chat.completions.create(
        model="haiku",
        messages=[{"role": "user", "content": "What is 2+2? Answer with just the number."}],
        timeout=60,
    )
    assert len(completion.choices) == 1
    content = completion.choices[0].message.content or ""
    assert "4" in content
    assert completion.usage.total_tokens > 0


def test_live_envelope_populated():
    """Verify the JSON envelope fields are captured after a live run."""
    client = ccc.ClaudeCodeClient()
    client.chat.completions.create(
        model="haiku",
        messages=[{"role": "user", "content": "Say hello in one word."}],
        timeout=60,
    )
    env = client._last_envelope
    assert env.get("session_id")
    assert "total_cost_usd" in env
    assert "usage" in env
