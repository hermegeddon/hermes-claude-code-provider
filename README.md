# hermes-claude-code-provider

A [Hermes Agent](https://hermes-agent.nousresearch.com) **model provider plugin** that
exposes models available through the [`claude` CLI](https://code.claude.com)
(Fable, Opus, Sonnet, Haiku) as selectable chat models.

Each chat turn is routed through `claude -p` (print mode), so inference rides your
**Claude Pro/Max subscription** instead of per-token Anthropic API billing. Anthropic
only allows subscription use through the official Claude Code harness — this plugin
makes that harness look like a normal provider to Hermes.

## How it works

```
Hermes chat turn
  → ClaudeCodeClient (OpenAI-compatible facade)
  → claude -p --model <selected> --output-format json --input-format text
  → JSON envelope { result, session_id, total_cost_usd, usage, ... }
  → normalized back to OpenAI ChatCompletion shape
  → Hermes tool loop continues normally
```

This follows the same proven pattern as Hermes's built-in `copilot-acp` provider —
the only other provider that shells out to a subprocess instead of calling an HTTP
endpoint.

## Installation

### As a Hermes drop-in plugin

```bash
git clone https://github.com/hermegeddon/hermes-claude-code-provider.git \
  ~/.hermes/plugins/model-providers/claude-code
```

Or, in a `hermes-stuff`-style monorepo, add it as a submodule under
`plugins/` and dev-link it:

```bash
cd ~/dev/hermes-stuff
git submodule add https://github.com/hermegeddon/hermes-claude-code-provider.git \
  plugins/claude-code-provider
ln -s ~/dev/hermes-stuff/plugins/claude-code-provider \
  ~/.hermes/plugins/model-providers/claude-code
```

### Core patch required

The provider plugin is a drop-in, but the client-construction seam in Hermes core
needs a small branch (mirroring the existing `copilot-acp` wiring) so Hermes knows to
instantiate `ClaudeCodeClient` instead of the default OpenAI client. See
[`docs/core-patch.md`](docs/core-patch.md).

## Configuration

```yaml
model:
  provider: "claude-code"
  default: "fable"
```

Environment overrides (all optional):

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_CODE_PROVIDER_BIN` | `claude` | Path to the `claude` CLI binary |
| `CLAUDE_CODE_PROVIDER_TIMEOUT` | `600` | Per-request timeout (seconds) |
| `CLAUDE_CODE_PROVIDER_EFFORT` | _(unset)_ | Effort level: `low\|medium\|high\|xhigh\|max` |

## Available models

Model aliases accepted by `claude --model`:

| Alias | Full slug |
|---|---|
| `fable` | `claude-fable-5` |
| `opus` | `claude-opus-4-8` |
| `sonnet` | `claude-sonnet-4-7` |
| `haiku` | `claude-haiku-4-5-20251001` |

## Design stance

**No native Claude Code tools by default.** The plugin runs `claude -p` with
`--tools ""` (tool-free), making Claude a pure reasoning/text model inside Hermes's
existing tool loop. Hermes keeps its tools; Claude Code just thinks and answers.
Native tool access is a possible future opt-in tier.

This is distinct from the
[`claude-code-runtime`](https://github.com/hermegeddon/hermes-claude-code-runtime)
plugin, which treats Claude Code as a **supervised delegated runtime** for bounded
T0–T2 analysis/drafting tasks. This provider is for **main-model use** — selecting
Fable 5 as your chat model.

## License

AGPL-3.0-or-later
