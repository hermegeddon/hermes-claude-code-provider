"""Claude Code model provider for Hermes Agent.

Exposes models available through the ``claude`` CLI (Fable, Opus, Sonnet, Haiku)
as selectable Hermes chat models. Each request shells out to ``claude -p`` in
print mode, riding the Claude Pro/Max subscription instead of per-token API billing.

Architecture follows the built-in ``copilot-acp`` provider: a marker ``base_url``
(``claude-code://local``), ``auth_type="external_process"``, and a custom
OpenAI-compatible client facade (``ClaudeCodeClient``) instantiated by a small
core patch in Hermes's client-construction seam.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

try:
    from providers import register_provider
    from providers.base import ProviderProfile
except ImportError:  # Standalone/testing context — Hermes not on path
    _HAS_HERMES = False

    def register_provider(_profile: object) -> None:  # type: ignore[misc]
        """No-op stub when imported outside Hermes."""

    class ProviderProfile:  # type: ignore[no-redef]
        """Minimal stub so the profile can be constructed for testing."""

        def __init__(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                setattr(self, key, value)

        def fetch_models(self, **_: Any) -> None:
            return None
else:
    _HAS_HERMES = True

CLAUDE_CODE_MARKER_BASE_URL = "claude-code://local"

# Model aliases accepted by ``claude --model``. Kept as a curated fallback list
# because there is no live catalog endpoint to query — the CLI resolves aliases
# itself. Full slugs (e.g. ``claude-fable-5``) also work.
_FALLBACK_MODELS = (
    "fable",
    "opus",
    "sonnet",
    "haiku",
    "claude-fable-5",
    "claude-opus-4-8",
    "claude-sonnet-4-7",
    "claude-haiku-4-5-20251001",
)


class ClaudeCodeProfile(ProviderProfile):
    """Claude Code — external CLI process, no REST models endpoint.

    The ``claude`` binary manages its own authentication (Claude Pro/Max
    subscription), so this profile declares no ``env_vars`` and uses
    ``auth_type="external_process"``. Model discovery returns ``None`` (no
    HTTP catalog); the fallback list covers common aliases.
    """

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        """Model listing is handled by the ``claude`` CLI itself."""
        return None


claude_code = ClaudeCodeProfile(
    name="claude-code",
    # Include "claude-code" itself in aliases so we override the anthropic
    # plugin's alias mapping (_ALIASES["claude-code"] -> "anthropic"). User
    # plugins register after bundled ones (last-writer-wins), so this reclaims
    # the canonical name for our profile.
    aliases=("claude-code", "claude-code-runtime-provider", "claude-code-provider"),
    api_mode="chat_completions",
    env_vars=(),
    base_url=CLAUDE_CODE_MARKER_BASE_URL,
    auth_type="external_process",
    display_name="Claude Code (subscription via CLI)",
    description="Route through the claude binary to use Claude Pro/Max subscription pricing.",
    fallback_models=_FALLBACK_MODELS,
)


def register() -> None:
    """Entry point for pip-installed plugins."""
    register_provider(claude_code)


register_provider(claude_code)
