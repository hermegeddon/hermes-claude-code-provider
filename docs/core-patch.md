# Core patch for hermes-agent

The provider plugin is a drop-in, but Hermes core needs one small branch in its
client-construction seam so it knows to instantiate `ClaudeCodeClient` instead
of the default OpenAI client. This mirrors the existing `copilot-acp` wiring
exactly.

## File: `agent/agent_runtime_helpers.py`

Find the `copilot-acp` branch (search for `agent.provider == "copilot-acp"`).
Add an equivalent `claude-code` branch immediately after it:

```python
if agent.provider == "copilot-acp" or str(client_kwargs.get("base_url", "")).startswith("acp://copilot"):
    from agent.copilot_acp_client import CopilotACPClient

    client = CopilotACPClient(**client_kwargs)
    _ra().logger.info(
        "Copilot ACP client created (%s, shared=%s) %s",
        reason,
        shared,
        agent._client_log_context(),
    )
    return client

# --- BEGIN claude-code provider patch ---
if agent.provider == "claude-code" or str(client_kwargs.get("base_url", "")).startswith("claude-code://"):
    try:
        from claude_code_client import ClaudeCodeClient
    except ImportError:
        # Plugin not installed — fall through to normal client construction
        pass
    else:
        client = ClaudeCodeClient(**client_kwargs)
        _ra().logger.info(
            "Claude Code provider client created (%s, shared=%s) %s",
            reason,
            shared,
            agent._client_log_context(),
        )
        return client
# --- END claude-code provider patch ---
```

The `try/except ImportError` makes the patch safe even when the plugin is not
installed — it silently falls through to normal client construction. This means
the patch can land in the main hermes-agent codebase without requiring every
user to install this plugin.

## Why a core patch?

Hermes's transport abstraction assumes HTTP endpoints (`chat_completions`,
`codex_responses`, `anthropic_messages`, `bedrock_converse`). There is no
generic "subprocess transport" registration point — the client-construction
seam in `agent_runtime_helpers.py` is hardcoded per-provider for non-HTTP
backends. The only existing precedent is `copilot-acp`, which uses the same
pattern: a marker `base_url`, `auth_type="external_process"`, and a dedicated
branch in the client factory.

A future Hermes architecture improvement could add a generic subprocess-
transport registration API (e.g. `register_subprocess_client(provider, cls)`),
which would make this patch unnecessary. Until then, this ~10-line branch is
the paved road.
