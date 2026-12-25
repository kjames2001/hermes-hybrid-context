# hermes-hybrid-context

A context engine for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that combines two ideas:

1. **ObservationPack, on every model.** Tool results of 4 KB or more are saved to disk. Folding is ReFold-style: results outside the 3 most recently first-seen fold after the model has seen each in full twice; the 3 most recent (and a lone oversized result) get 3 extra full sends before folding. Folding is DeLoop-style: results are archived by a canonical hash (CRLF, trailing whitespace, and blank-line runs normalized), so whitespace-noise duplicates share one handle and one archive file. A fold keeps a header, the first 2,048 characters, the last 1,536 characters, and up to 20 structural symbol lines from the omitted middle (also found inside JSON-wrapped tool output with escaped newlines, and behind read_file / `cat -n` line numbers). At most 3 new folds happen per request pass, oldest first, unless the deferred backlog exceeds 24,000 characters (e.g. after a resume), in which case the whole backlog folds at once. Folds are sticky: a folded result is never re-expanded on a later pass (that would rewrite earlier request bytes and break the provider prompt cache), except by the query guard. The query guard keeps full any result that overlaps the latest user message (Latin words and Chinese bigrams, with Hermes's injected `<memory-context>` recall removed first). The `obs_recall` tool pages the exact canonical original back. Stored conversation history is never changed; only the outgoing request is.
2. **Compaction routed by endpoint.** When the conversation has to be summarized:
   - **Local endpoint** (loopback, RFC-1918, Tailscale CGNAT, bare hostnames, as decided by Hermes's own `is_local_endpoint`): the summary is the deterministic [vcc](https://github.com/danbiocchi/hermes-vcc-engine) projection. It makes no model call and finishes in milliseconds instead of the minutes a local 27B model can take.
   - **Any other endpoint:** the stock Hermes LLM summary runs unchanged.

   The endpoint is checked at every compaction, so a model switch partway through a session is followed.

## Why

On a cloud model the stock summary costs seconds and reads well. On a local model the same 200,000-character summary request can block the chat for many minutes. This engine keeps the stock behaviour where it is cheap and removes the model call where it is expensive. ObservationPack slows how fast the context fills, so compaction happens less often either way.

## Install

```bash
git clone https://github.com/kjames2001/hermes-hybrid-context ~/.hermes/plugins/hybrid-context
hermes plugins enable hybrid-context
hermes config set context.engine hybrid      # top-level key
# Hermes loads one context-engine plugin at a time; disable any other (e.g. hermes-lcm):
hermes plugins disable hermes-lcm
# restart the gateway / CLI session
```

Revert with `hermes config set context.engine compressor`.

When `context.engine` is set, Hermes adds the `context_engine` toolset to every platform automatically, so `obs_recall` is available without further configuration.

## Configuration

- The `compression:` section of `config.yaml` (threshold, protect_first_n, protect_last_n, ...) is honoured as usual.
- vcc options go under `context.vcc`: `budget_ratio` (default 0.06), `min_budget_tokens` (1500), `max_budget_tokens` (8000), `fallback_to_llm` (true), `fast_anchors` (true).
- Archives are written to `~/.hermes/obs-pack/<session_id>/<canonical sha256-16>.txt`, with fold bookkeeping (send counts, first-seen order, folded set; no tool output) in `_state.json` beside them. That state follows the conversation: it is carried across compaction rotation (the archives still in use are rewritten into the new session's folder), restored when a new engine instance binds an existing session (agent-cache eviction, gateway restart), deleted by `/new` and `/reset` on the same session, and restored by `/resume`. It is rewritten only when something it records changes, send counts stop at the fold threshold, and once a day the state file and the archives a live conversation still uses are touched, so the 30-day prune never removes an archive that a fold points at. Files older than 30 days are deleted once per process. ReFold constants (`REFOLD_KEEP_RECENT`, `REFOLD_STRIDE`, `SYMBOL_BUDGET_LINES`, query-guard thresholds) are module constants in `engine.py`, not config keys, in this first version.

## Verify

After a restart the log shows `Plugin 'hybrid-context' registered context engine: hybrid`. Each compaction logs either:

- `hybrid: local endpoint ... -> vcc projection`, then `vcc: projected N turns into M chars in X ms (no LLM call)`, or
- `hybrid: non-local endpoint ... -> stock LLM summary`.

## Compatibility

- Tested on Hermes Agent v0.21.6+302. The upstream vcc manifest asks for >= 0.21.7, but every Hermes internal it relies on exists in 0.21.6+302, and vcc's 91 tests pass there.
- vcc relies on private `ContextCompressor` methods. At start-up it checks each one exists. If a Hermes update removes one, vcc logs a warning and falls back to the stock summary.

## Tests

```bash
HERMES_AGENT_DIR=/path/to/hermes-agent \
PYTHONPATH=/path/to/hermes-agent \
/path/to/hermes-agent/venv/bin/python -m pytest -q tests
```

The tests cover:

- registration and per-agent cloning;
- the local route making no LLM call;
- the cloud route using the stock summary;
- following a model switch;
- the auxiliary-window cap applying only on the cloud route;
- packing and paged recall, including path-traversal rejection;
- recall across session-id rotation;
- fold state carried across compaction rotation, restored for a new engine on the same session, cleared by a same-session `/new` and restored by `/resume`, written only on change, with capped counts, daily touching of live files (so the prune spares them), and corrupt-state and unsafe-session-id handling;
- the ReFold keep-recent horizon, sticky folds (no oscillation), stride and the backlog valve, DeLoop canonical dedup, the query guard (memory-context stripping, Chinese bigrams), and symbol lines in folds, including escaped-JSON and line-numbered output;
- the status fields.

The tests make no network calls.

## Credits

- **ObservationPack** design: NVIDIA [SoL-Pi](https://github.com/NVlabs/SoL-Pi) (MIT), V2 settings.
- **vcc** projection: [hermes-vcc-engine](https://github.com/danbiocchi/hermes-vcc-engine) by danbiocchi (Apache-2.0), vendored unmodified under `vcc/` at commit `31ee4fe` (v0.4.1). See `vcc/LICENSE` and `vcc/NOTICE`.
- **ReFold / DeLoop mechanisms** (keep-recent folding, canonical-hash dedup, symbol-preserving stubs, query guard): [sfoltire](https://github.com/jonidimo/sfoltire) by jonidimo (AGPL-3.0-only), reimplemented in Python; mechanisms only, no sfoltire code copied.
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT).

## License

MIT for the code outside `vcc/`. Apache-2.0 for `vcc/`.
