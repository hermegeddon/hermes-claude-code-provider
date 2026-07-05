# Security Policy

## Authentication

This plugin does **not** handle credentials directly. The `claude` CLI binary
manages its own authentication via credentials stored under `~/.claude/`
(Claude Pro/Max subscription OAuth). The plugin constructs a minimal subprocess
environment that passes through only the OS-level variables the CLI needs
(`HOME`, `PATH`, `LANG`, etc.) — no API keys, tokens, or secrets are injected
by the plugin.

## Subprocess scope

Each request spawns a single `claude -p` process with:
- `--tools ""` — no native Claude Code tools enabled by default
- `--input-format text` / `--output-format json` — deterministic I/O
- Bounded timeout (default 600s, configurable)
- `cwd` set to the current working directory

The plugin does not pass Hermes credentials, gateway tokens, or user secrets
into the subprocess environment.

## Reporting

Report security issues via GitHub Issues on this repository.
