# Archived: moved to `hermegeddon/hermes-claude-code`

This standalone repository is retired and preserved as a read-only historical source.

The maintained provider now lives at:

- <https://github.com/hermegeddon/hermes-claude-code/tree/main/plugins/claude-code-provider>
- migration guide: <https://github.com/hermegeddon/hermes-claude-code/blob/main/docs/migration.md>

## Install from the canonical repository

```bash
hermes plugins install hermegeddon/hermes-claude-code/plugins/claude-code-provider
hermes plugins enable claude-code-provider
```

Installation and enablement do not change the configured default model. Selecting the `claude-code` provider remains a separate, explicit choice.

## Historical anchor

The canonical repository imported this standalone source at commit `ddd7c4b82a1a8ab2b3073f017d351494fe40c346` and records subsequent reviewed changes in its provenance manifests. Existing tags, commits, issues, and links here remain available for historical reference, but new fixes belong in the canonical provider subtree.

## License

The provider remains AGPL-3.0-or-later; see [`LICENSE`](LICENSE).
