"""OpenAI-compatible facade that forwards Hermes requests to ``claude -p``.

This adapter lets Hermes treat the Claude Code CLI as a chat-style backend.
Each request runs ``claude -p`` in print mode with JSON output, sends the
formatted conversation as a text prompt via stdin, parses the JSON envelope,
and converts the result back into the minimal shape Hermes expects from an
OpenAI client.

Mirrors the architecture of ``agent/copilot_acp_client.py`` — the only other
Hermes provider that shells out to a subprocess instead of calling an HTTP
endpoint.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

DEFAULT_CLAUDE_BIN = "claude"
DEFAULT_TIMEOUT_SECONDS = 600.0
_MARKER_BASE_URL = "claude-code://local"

# Tool-call extraction: Claude may emit <tool_call>{...}</tool_call> blocks
# when prompted to. Same pattern as copilot-acp.
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_FALLBACK_WARNING_KIND = "model_refusal_fallback"


def _resolve_claude_bin() -> str:
    return (
        os.getenv("CLAUDE_CODE_PROVIDER_BIN", "").strip()
        or os.getenv("CLAUDE_BIN", "").strip()
        or DEFAULT_CLAUDE_BIN
    )


def _resolve_timeout() -> float:
    raw = os.getenv("CLAUDE_CODE_PROVIDER_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        return max(float(raw), 1.0)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS


def _resolve_effort() -> str | None:
    effort = os.getenv("CLAUDE_CODE_PROVIDER_EFFORT", "").strip().lower()
    if effort in ("low", "medium", "high", "xhigh", "max"):
        return effort
    return None


def _resolve_cwd() -> str:
    return str(Path(os.getcwd()).resolve())


def _build_subprocess_env() -> dict[str, str]:
    """Minimal environment for the Claude CLI subprocess.

    The ``claude`` binary manages its own authentication (credentials stored
    under ``~/.claude/``), so we pass through only the env vars it needs to
    locate its config and run correctly.
    """
    allowed_keys = {
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "TERM",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "SSH_AUTH_SOCK",
        "CLAUDE_CONFIG_DIR",
    }
    env = {key: value for key, value in os.environ.items() if key in allowed_keys and value}
    env.setdefault("PATH", os.defpath)
    home = os.path.expanduser("~")
    if home and home != "~":
        env.setdefault("HOME", home)
    return env


def _render_message_content(content: Any) -> str:
    """Extract plain text from an OpenAI message content field."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip()
        if "content" in content and isinstance(content.get("content"), str):
            return str(content.get("content") or "").strip()
        return json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return str(content).strip()


def _format_messages_as_prompt(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> str:
    """Format an OpenAI-format conversation as a text prompt for ``claude -p``.

    Claude Code print mode takes a single text prompt via stdin. We render the
    full conversation history into a structured text block so Claude can
    continue it naturally. This mirrors the copilot-acp approach.
    """
    sections: list[str] = []

    if model:
        sections.append(f"(Model requested by caller: {model})")

    if isinstance(tools, list) and tools:
        tool_specs: list[dict[str, Any]] = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            tool_specs.append(
                {
                    "name": name.strip(),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        if tool_specs:
            sections.append(
                "Available tools (OpenAI function schema). "
                "When you need to call a tool, emit ONLY a "
                "<tool_call>{...}</tool_call> block containing one JSON object "
                "with fields id, type, function{name, arguments}. "
                "arguments must be a JSON string.\n"
                + json.dumps(tool_specs, ensure_ascii=False)
            )

    if tool_choice is not None:
        sections.append(f"Tool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}")

    transcript: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "unknown").strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            role = "context"

        content = message.get("content")
        rendered = _render_message_content(content)
        if role == "tool":
            # Include tool-call results as context
            tool_call_id = message.get("tool_call_id", "")
            if tool_call_id:
                rendered = f"[tool_call_id={tool_call_id}]\n{rendered}"
        if not rendered:
            continue

        label = {
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
            "tool": "Tool result",
            "context": "Context",
        }.get(role, role.title())
        transcript.append(f"{label}:\n{rendered}")

    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))

    sections.append("Continue the conversation from the latest user request.")
    return "\n\n".join(section.strip() for section in sections if section and section.strip())


def _extract_tool_calls_from_text(text: str) -> list[Any]:
    """Extract <tool_call>{...}</tool_call> blocks from Claude's text response."""
    tool_calls: list[Any] = []
    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        fn = obj.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        tool_calls.append(
            SimpleNamespace(
                id=str(obj.get("id") or f"call_{len(tool_calls)}"),
                type="function",
                function=SimpleNamespace(
                    name=name,
                    arguments=str(fn.get("arguments") or "{}"),
                ),
            )
        )
    return tool_calls


def _strip_tool_call_blocks(text: str) -> str:
    """Remove <tool_call>...</tool_call> blocks from the response text."""
    return _TOOL_CALL_BLOCK_RE.sub("", text).strip()


def _build_usage(envelope: dict[str, Any]) -> SimpleNamespace:
    """Extract token usage from the Claude JSON envelope."""
    usage = envelope.get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_creation = int(usage.get("cache_creation_input_tokens") or 0)
    return SimpleNamespace(
        prompt_tokens=input_tokens + cache_read,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens + cache_read + cache_creation,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cache_read),
    )


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    data = getattr(value, "__dict__", None)
    if isinstance(data, dict):
        return data
    return {}


def _model_name(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    data = _as_dict(value)
    model = data.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return None


def _dedupe_warnings(warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for warning in warnings:
        key = (
            warning.get("kind"),
            warning.get("original_model"),
            warning.get("fallback_model"),
            warning.get("trigger"),
            warning.get("api_refusal_category"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(warning)
    return deduped


def _extract_provider_warnings(envelope: dict[str, Any], requested_model: str | None = None) -> list[dict[str, Any]]:
    """Extract non-fatal provider warnings from a Claude Code JSON envelope.

    Claude Code print/SDK mode can dispatch the requested Fable model and then
    emit an explicit server-side ``model_refusal_fallback`` event that retries
    on Opus.  That is not a process error, but it must not be silent: callers
    should see a visible warning while still receiving the final text.
    """
    warnings: list[dict[str, Any]] = []
    if not isinstance(envelope, dict):
        return warnings

    requested = requested_model.strip() if isinstance(requested_model, str) and requested_model.strip() else None

    def add_warning(
        *,
        original_model: Any = None,
        fallback_model: Any = None,
        trigger: Any = None,
        api_refusal_category: Any = None,
        message: Any = None,
        source: str,
    ) -> None:
        original = _model_name(original_model) or requested
        fallback = _model_name(fallback_model)
        warning = {
            "kind": _FALLBACK_WARNING_KIND,
            "source": source,
        }
        if original:
            warning["original_model"] = original
        if fallback:
            warning["fallback_model"] = fallback
        if isinstance(trigger, str) and trigger.strip():
            warning["trigger"] = trigger.strip()
        if isinstance(api_refusal_category, str) and api_refusal_category.strip():
            warning["api_refusal_category"] = api_refusal_category.strip()
        if isinstance(message, str) and message.strip():
            warning["message"] = message.strip()
        warnings.append(warning)

    if envelope.get("subtype") == _FALLBACK_WARNING_KIND:
        add_warning(
            original_model=envelope.get("originalModel") or envelope.get("original_model"),
            fallback_model=envelope.get("fallbackModel") or envelope.get("fallback_model"),
            trigger=envelope.get("trigger"),
            api_refusal_category=envelope.get("apiRefusalCategory") or envelope.get("api_refusal_category"),
            message=envelope.get("result") or envelope.get("message"),
            source="envelope",
        )

    block_sources: list[Any] = []
    for key in ("content_blocks", "contentBlocks", "content"):
        value = envelope.get(key)
        if isinstance(value, list):
            block_sources.extend(value)
    message_obj = envelope.get("message")
    if isinstance(message_obj, dict):
        for key in ("content", "content_blocks", "contentBlocks"):
            value = message_obj.get(key)
            if isinstance(value, list):
                block_sources.extend(value)

    for block in block_sources:
        block_data = _as_dict(block)
        if block_data.get("type") != "fallback":
            continue
        add_warning(
            original_model=block_data.get("from"),
            fallback_model=block_data.get("to"),
            message=block_data.get("text") or block_data.get("message"),
            source="content_block",
        )

    usage_iterations = envelope.get("usage_iterations") or envelope.get("usageIterations")
    if not isinstance(usage_iterations, list):
        usage = envelope.get("usage")
        if isinstance(usage, dict):
            usage_iterations = usage.get("iterations") or usage.get("usage_iterations")
    if isinstance(usage_iterations, list):
        first_model: str | None = requested
        for item in usage_iterations:
            item_data = _as_dict(item)
            model = _model_name(item_data.get("model"))
            if model and not first_model and item_data.get("type") != "fallback_message":
                first_model = model
            if item_data.get("type") == "fallback_message":
                add_warning(
                    original_model=first_model,
                    fallback_model=model,
                    source="usage_iterations",
                )

    return _dedupe_warnings(warnings)


class _ClaudeCodeChatCompletions:

    def __init__(self, client: "ClaudeCodeClient"):
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        return self._client._create_chat_completion(**kwargs)


class _ClaudeCodeChatNamespace:
    def __init__(self, client: "ClaudeCodeClient"):
        self.completions = _ClaudeCodeChatCompletions(client)


class ClaudeCodeClient:
    """Minimal OpenAI-client-compatible facade for the Claude Code CLI.

    Hermes constructs this instead of the default ``openai.OpenAI`` client when
    ``agent.provider == "claude-code"`` (via a small core patch mirroring the
    ``copilot-acp`` wiring). The facade exposes ``.chat.completions.create()``
    which runs ``claude -p``, parses the JSON envelope, and returns a
    ``SimpleNamespace`` shaped like an OpenAI ChatCompletion.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        timeout: Any = None,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "claude-code"
        self.base_url = base_url or _MARKER_BASE_URL
        self._default_headers = dict(default_headers or {})
        self._claude_bin = _resolve_claude_bin()
        self._default_timeout = _resolve_timeout()
        self._default_effort = _resolve_effort()
        self._cwd = _resolve_cwd()
        self.chat = _ClaudeCodeChatNamespace(self)
        self.is_closed = False

    def close(self) -> None:
        self.is_closed = True

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        **_: Any,
    ) -> Any:
        prompt_text = _format_messages_as_prompt(
            messages or [],
            model=model,
            tools=tools,
            tool_choice=tool_choice,
        )

        # Normalise timeout: run_agent.py may pass an httpx.Timeout object
        # (used natively by the OpenAI SDK) rather than a plain float.
        if timeout is None:
            effective_timeout = self._default_timeout
        elif isinstance(timeout, (int, float)):
            effective_timeout = float(timeout)
        else:
            # httpx.Timeout or similar — pick the largest component.
            candidates = [
                getattr(timeout, attr, None)
                for attr in ("read", "write", "connect", "pool", "timeout")
            ]
            numeric = [float(v) for v in candidates if isinstance(v, (int, float))]
            effective_timeout = max(numeric) if numeric else self._default_timeout

        result_text = self._run_prompt(
            prompt_text,
            model=model,
            timeout_seconds=effective_timeout,
        )

        tool_calls = _extract_tool_calls_from_text(result_text)
        cleaned_text = _strip_tool_call_blocks(result_text)

        envelope = getattr(self, "_last_envelope", {}) or {}
        usage = _build_usage(envelope)
        cost_usd = envelope.get("total_cost_usd") if isinstance(envelope, dict) else None
        provider_warnings = (
            _extract_provider_warnings(envelope, requested_model=model)
            if isinstance(envelope, dict)
            else []
        )

        assistant_message = SimpleNamespace(
            content=cleaned_text or None,
            tool_calls=tool_calls or None,
            reasoning=None,
            reasoning_content=None,
            reasoning_details=None,
            provider_warnings=provider_warnings or None,
        )
        finish_reason = "tool_calls" if tool_calls else "stop"
        choice = SimpleNamespace(message=assistant_message, finish_reason=finish_reason)
        completion = SimpleNamespace(
            choices=[choice],
            usage=usage,
            model=model or "claude-code",
            id=f"claude-code-{envelope.get('session_id', 'n/a')}" if isinstance(envelope, dict) else "claude-code",
            _cost_usd=cost_usd,
            _session_id=envelope.get("session_id") if isinstance(envelope, dict) else None,
            _provider_warnings=provider_warnings or None,
        )

        if stream:
            return _completion_to_stream_chunks(completion)
        return completion

    def _run_prompt(
        self,
        prompt_text: str,
        *,
        model: str | None,
        timeout_seconds: float,
    ) -> str:
        argv: list[str] = [
            self._claude_bin,
            "--model", model or "fable",
            "-p",
            "--input-format", "text",
            "--output-format", "json",
            "--tools", "",  # No native Claude Code tools — Hermes keeps its own tool loop
        ]
        effort = self._default_effort
        if effort:
            argv.extend(["--effort", effort])

        try:
            cp = subprocess.run(
                argv,
                input=prompt_text,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_build_subprocess_env(),
                cwd=self._cwd,
                timeout=timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start Claude Code binary '{self._claude_bin}'. "
                "Install Claude Code or set CLAUDE_CODE_PROVIDER_BIN."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Claude Code CLI timed out after {timeout_seconds}s."
            ) from exc

        if cp.returncode != 0:
            stderr_snippet = (cp.stderr or "").strip()[-500:]
            raise RuntimeError(
                f"Claude Code CLI exited with code {cp.returncode}.\n"
                f"stderr: {stderr_snippet}"
            )

        stdout = cp.stdout or ""
        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError as exc:
            # Fallback: treat raw stdout as text if it's not valid JSON
            self._last_envelope = {}
            return stdout.strip()

        if not isinstance(envelope, dict):
            self._last_envelope = {}
            return str(envelope)

        self._last_envelope = envelope

        if envelope.get("is_error"):
            api_error = envelope.get("api_error_status") or "unknown"
            result_text = envelope.get("result") or ""
            raise RuntimeError(
                f"Claude Code CLI returned an error (api_error_status={api_error}). "
                f"Result: {result_text[:500]}"
            )

        return str(envelope.get("result") or "").strip()


def _completion_to_stream_chunks(completion: SimpleNamespace) -> list[SimpleNamespace]:
    """Convert a non-streaming completion into stream-style chunks.

    This is a minimal streaming simulation: emit one content chunk, then a
    final chunk with the finish reason. True token-by-token streaming via
    ``--output-format stream-json`` is a future enhancement.
    """
    choice = completion.choices[0]
    content = choice.message.content or ""

    chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=content,
                    role="assistant",
                    provider_warnings=getattr(choice.message, "provider_warnings", None),
                ),
                finish_reason=None,
            )
        ],
        usage=None,
        model=completion.model,
        id=completion.id,
        _provider_warnings=getattr(completion, "_provider_warnings", None),
    )
    final_chunk = SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(),
                finish_reason=choice.finish_reason,
            )
        ],
        usage=completion.usage,
        model=completion.model,
        id=completion.id,
        _provider_warnings=getattr(completion, "_provider_warnings", None),
    )
    return [chunk, final_chunk]
