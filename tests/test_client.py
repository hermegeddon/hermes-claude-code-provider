"""Tests for the Claude Code provider client.

These tests cover message formatting, tool-call extraction, envelope parsing,
and client construction — all without requiring a live ``claude`` binary.
Live integration tests live in ``test_live_smoke.py`` and are skipped unless
``claude`` is on PATH.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import claude_code_client as ccc


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------

class TestFormatMessagesAsPrompt:
    def test_simple_user_message(self):
        messages = [{"role": "user", "content": "Hello, world!"}]
        prompt = ccc._format_messages_as_prompt(messages, model="haiku")
        assert "User:" in prompt
        assert "Hello, world!" in prompt
        assert "haiku" in prompt
        assert "Continue the conversation" in prompt

    def test_system_message_rendered(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi"},
        ]
        prompt = ccc._format_messages_as_prompt(messages)
        assert "System:" in prompt
        assert "You are a helpful assistant." in prompt
        assert "User:" in prompt

    def test_assistant_message_in_transcript(self):
        messages = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "Four."},
            {"role": "user", "content": "And 3+3?"},
        ]
        prompt = ccc._format_messages_as_prompt(messages)
        assert prompt.count("User:") == 2
        assert "Assistant:" in prompt
        assert "Four." in prompt

    def test_tool_result_message(self):
        messages = [
            {"role": "user", "content": "Check the weather"},
            {"role": "assistant", "content": None, "tool_calls": []},
            {"role": "tool", "content": "Sunny, 72F", "tool_call_id": "call_1"},
        ]
        prompt = ccc._format_messages_as_prompt(messages)
        assert "Tool result:" in prompt
        assert "Sunny, 72F" in prompt
        assert "tool_call_id=call_1" in prompt

    def test_multipart_content_rendered(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Part one"}, {"type": "text", "text": "Part two"}]},
        ]
        prompt = ccc._format_messages_as_prompt(messages)
        assert "Part one" in prompt
        assert "Part two" in prompt

    def test_empty_messages_produces_valid_prompt(self):
        prompt = ccc._format_messages_as_prompt([])
        assert "Continue the conversation" in prompt

    def test_tools_included_when_provided(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        prompt = ccc._format_messages_as_prompt(
            [{"role": "user", "content": "weather?"}], tools=tools
        )
        assert "get_weather" in prompt
        assert "Available tools" in prompt

    def test_unknown_role_becomes_context(self):
        messages = [{"role": "developer", "content": "dev note"}]
        prompt = ccc._format_messages_as_prompt(messages)
        assert "Context:" in prompt


# ---------------------------------------------------------------------------
# Tool-call extraction
# ---------------------------------------------------------------------------

class TestExtractToolCalls:
    def test_single_tool_call_block(self):
        text = 'Before <tool_call>{"id":"call_1","type":"function","function":{"name":"foo","arguments":"{\\"x\\":1}"}}</tool_call> After'
        calls = ccc._extract_tool_calls_from_text(text)
        assert len(calls) == 1
        assert calls[0].id == "call_1"
        assert calls[0].function.name == "foo"
        assert calls[0].function.arguments == '{"x":1}'

    def test_multiple_tool_call_blocks(self):
        text = (
            '<tool_call>{"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}}</tool_call>'
            '<tool_call>{"id":"c2","type":"function","function":{"name":"b","arguments":"{}"}}</tool_call>'
        )
        calls = ccc._extract_tool_calls_from_text(text)
        assert len(calls) == 2
        assert calls[0].function.name == "a"
        assert calls[1].function.name == "b"

    def test_no_tool_calls(self):
        text = "Just a normal response."
        calls = ccc._extract_tool_calls_from_text(text)
        assert calls == []

    def test_invalid_json_in_block_skipped(self):
        text = "<tool_call>{bad json}</tool_call>"
        calls = ccc._extract_tool_calls_from_text(text)
        assert calls == []

    def test_missing_id_gets_generated(self):
        text = '<tool_call>{"type":"function","function":{"name":"foo","arguments":"{}"}}</tool_call>'
        calls = ccc._extract_tool_calls_from_text(text)
        assert len(calls) == 1
        assert calls[0].id.startswith("call_")

    def test_strip_tool_call_blocks(self):
        text = 'Result <tool_call>{"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}}</tool_call> tail'
        cleaned = ccc._strip_tool_call_blocks(text)
        assert "tool_call" not in cleaned
        assert "Result" in cleaned
        assert "tail" in cleaned


# ---------------------------------------------------------------------------
# Envelope parsing / usage
# ---------------------------------------------------------------------------

class TestBuildUsage:
    def test_basic_usage_extraction(self):
        envelope = {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": 200,
                "cache_creation_input_tokens": 30,
            }
        }
        usage = ccc._build_usage(envelope)
        assert usage.prompt_tokens == 300  # input + cache_read
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 380
        assert usage.prompt_tokens_details.cached_tokens == 200

    def test_empty_usage(self):
        usage = ccc._build_usage({})
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0

    def test_partial_usage_fields(self):
        envelope = {"usage": {"input_tokens": 10}}
        usage = ccc._build_usage(envelope)
        assert usage.prompt_tokens == 10
        assert usage.completion_tokens == 0


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------

class TestClaudeCodeClient:
    def test_defaults(self):
        client = ccc.ClaudeCodeClient()
        assert client.api_key == "claude-code"
        assert client.base_url == "claude-code://local"
        assert client._claude_bin == "claude"
        assert client.is_closed is False
        assert hasattr(client, "chat")

    def test_custom_values(self):
        client = ccc.ClaudeCodeClient(
            api_key="custom",
            base_url="custom://url",
            default_headers={"X-Test": "1"},
        )
        assert client.api_key == "custom"
        assert client.base_url == "custom://url"
        assert client._default_headers == {"X-Test": "1"}

    def test_close(self):
        client = ccc.ClaudeCodeClient()
        client.close()
        assert client.is_closed is True

    def test_chat_completions_create_exists(self):
        client = ccc.ClaudeCodeClient()
        assert callable(client.chat.completions.create)


# ---------------------------------------------------------------------------
# Subprocess invocation (mocked)
# ---------------------------------------------------------------------------

class TestRunPromptMocked:
    def _mock_envelope(self, result="Hello!", cost=0.01):
        return json.dumps({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": result,
            "session_id": "test-session-123",
            "total_cost_usd": cost,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        })

    def test_successful_run(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = self._mock_envelope("Bonjour!")
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp) as mock_run:
            result = client._run_prompt("test prompt", model="haiku", timeout_seconds=30)

        assert result == "Bonjour!"
        assert client._last_envelope["session_id"] == "test-session-123"
        assert client._last_envelope["total_cost_usd"] == 0.01

        call_args = mock_run.call_args
        argv = call_args[0][0] if call_args[0] else call_args.kwargs.get("argv", [])
        assert "claude" in argv
        assert "-p" in argv
        assert "--model" in argv
        assert "haiku" in argv
        assert "--output-format" in argv
        assert "json" in argv

    def test_error_envelope_raises(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = json.dumps({
            "is_error": True,
            "api_error_status": "overloaded",
            "result": "Model is overloaded",
        })
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            with pytest.raises(RuntimeError, match="overloaded"):
                client._run_prompt("test", model="haiku", timeout_seconds=30)

    def test_nonzero_exit_raises(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 1
        mock_cp.stdout = ""
        mock_cp.stderr = "Some error"

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            with pytest.raises(RuntimeError, match="code 1"):
                client._run_prompt("test", model="haiku", timeout_seconds=30)

    def test_binary_not_found(self):
        client = ccc.ClaudeCodeClient()
        with patch("claude_code_client.subprocess.run", side_effect=FileNotFoundError()):
            with pytest.raises(RuntimeError, match="Could not start Claude Code"):
                client._run_prompt("test", model="haiku", timeout_seconds=30)

    def test_timeout(self):
        import subprocess as sp

        client = ccc.ClaudeCodeClient()
        with patch("claude_code_client.subprocess.run", side_effect=sp.TimeoutExpired(cmd="claude", timeout=5)):
            with pytest.raises(RuntimeError, match="timed out"):
                client._run_prompt("test", model="haiku", timeout_seconds=5)

    def test_invalid_json_falls_back_to_raw_text(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = "This is not JSON, just raw text."
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            result = client._run_prompt("test", model="haiku", timeout_seconds=30)

        assert result == "This is not JSON, just raw text."


# ---------------------------------------------------------------------------
# Full create() flow (mocked subprocess)
# ---------------------------------------------------------------------------

class TestCreateChatCompletionMocked:
    def test_basic_completion(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = json.dumps({
            "type": "result",
            "is_error": False,
            "result": "The answer is 42.",
            "session_id": "s-1",
            "total_cost_usd": 0.02,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        })
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            completion = client.chat.completions.create(
                model="haiku",
                messages=[{"role": "user", "content": "What is the answer?"}],
            )

        assert len(completion.choices) == 1
        assert completion.choices[0].message.content == "The answer is 42."
        assert completion.choices[0].finish_reason == "stop"
        assert completion.usage.prompt_tokens == 100
        assert completion.usage.completion_tokens == 10
        assert completion.model == "haiku"

    def test_completion_with_tool_calls(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = json.dumps({
            "type": "result",
            "is_error": False,
            "result": 'Let me check. <tool_call>{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\\"q\\":\\"test\\"}"}}</tool_call>',
            "session_id": "s-2",
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 50, "output_tokens": 20},
        })
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            completion = client.chat.completions.create(
                model="haiku",
                messages=[{"role": "user", "content": "look something up"}],
                tools=[{"type": "function", "function": {"name": "lookup"}}],
            )

        assert completion.choices[0].finish_reason == "tool_calls"
        assert completion.choices[0].message.tool_calls is not None
        assert len(completion.choices[0].message.tool_calls) == 1
        assert completion.choices[0].message.tool_calls[0].function.name == "lookup"
        assert "tool_call" not in (completion.choices[0].message.content or "")

    def test_stream_returns_chunks(self):
        client = ccc.ClaudeCodeClient()
        mock_cp = MagicMock()
        mock_cp.returncode = 0
        mock_cp.stdout = json.dumps({
            "type": "result",
            "is_error": False,
            "result": "Streaming response.",
            "session_id": "s-3",
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
        mock_cp.stderr = ""

        with patch("claude_code_client.subprocess.run", return_value=mock_cp):
            chunks = client.chat.completions.create(
                model="haiku",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )

        assert isinstance(chunks, list)
        assert len(chunks) == 2
        assert chunks[0].choices[0].delta.content == "Streaming response."
        assert chunks[1].choices[0].finish_reason == "stop"


# ---------------------------------------------------------------------------
# Stream conversion
# ---------------------------------------------------------------------------

class TestCompletionToStreamChunks:
    def test_stream_chunk_shape(self):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hi"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            model="haiku",
            id="test-id",
        )
        chunks = ccc._completion_to_stream_chunks(completion)
        assert len(chunks) == 2
        assert chunks[0].choices[0].delta.content == "Hi"
        assert chunks[1].choices[0].finish_reason == "stop"
