# hermes-hybrid-context

A context engine for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that combines two ideas:

1. **ObservationPack, on every model.** Tool results of 4 KB or more are saved to disk. After the model has seen one in full twice, the request keeps only a header, the first 2,048 characters and the last 1,536 characters. The `obs_recall` tool pages the exact original back. Stored conversation history is never changed; only the outgoing request is.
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
- Archives are written to `~/.hermes/obs-pack/<session_id>/<sha256-16>.txt`. Files older than 30 days are deleted once per process.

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
- the status fields.

The tests make no network calls.

## Credits

- **ObservationPack** design: NVIDIA [SoL-Pi](https://github.com/NVlabs/SoL-Pi) (MIT), V2 settings.
- **vcc** projection: [hermes-vcc-engine](https://github.com/danbiocchi/hermes-vcc-engine) by danbiocchi (Apache-2.0), vendored unmodified under `vcc/` at commit `31ee4fe` (v0.4.1). See `vcc/LICENSE` and `vcc/NOTICE`.
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT).

## License

MIT for the code outside `vcc/`. Apache-2.0 for `vcc/`.
